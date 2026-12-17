"""Preprocess resting-state EEG recordings (BIDS) and extract features.

Each recording is cleaned (cropping, band-pass filtering, resampling, bad channel
interpolation, average reference, ICA-based ocular artifact removal), cut into
fixed-length epochs, and epochs with excessive amplitude are dropped. The clean epochs
are then re-referenced to each reference of interest (e.g., average, linked mastoids,
current source density), and features are computed for each channel.

By default, the recordings are streamed from OpenNeuro: each one is downloaded to a
temporary folder, processed and deleted, so that the dataset is never stored locally.
Use --bids to process a local copy instead. The results of each recording are cached
(in <out>/recordings/, one file per feature, saved as soon as it is computed), so that an
interrupted run resumes where it stopped and a new feature is computed alone. On the HPC,
--shard splits the recordings across the tasks of an array job, and --epochs-cache keeps
the clean epochs of each recording, so that jobs computing different features of a
recording use the same epochs (see analysis/server/).

Outputs (in --out, by default data/features/<dataset>):
- features.csv: one row per recording x reference x channel, one column per feature
- features_epochs.csv.gz: one row per recording x reference x channel x epoch, for the
  features computed in each epoch (their median across epochs is also in features.csv)
- qc.csv: one row per recording, with preprocessing information
- params.json: preprocessing parameters

Example (from the repository root):
    python analysis/make_features.py --dataset ds005385 --n-subjects 10 --session ses-1
"""

import argparse
import json
import math
import os
import re
import shutil
import socket
import tempfile
import time
import warnings
from pathlib import Path

import mne
import neurokit2 as nk
import numpy as np
import pandas as pd
import scipy.signal
import scipy.spatial.distance
from autoreject import AutoReject
from joblib import Parallel, delayed
from scipy.stats import kurtosis

from download_data import download, download_metadata, list_subject_files

PARAMS = {
    "crop_edges": 2.0,  # seconds removed at the start and end of each recording
    "max_duration": 180.0,  # seconds kept after cropping (same length for all recordings)
    "l_freq": 1.0,  # band-pass filter (Hz)
    "h_freq": 45.0,
    "h_trans_bandwidth": 5.0,  # Hz; MNE's default (25% of h_freq) only attenuates 50-Hz line noise by ~5 dB
    "sfreq": 250,  # resampling frequency (Hz)
    "montage": "standard_1005",
    "bad_channel_z": 5.0,  # robust z-score threshold on log channel amplitude
    "ica_n_components": 20,
    "veog_proxies": ["Fp1", "Fp2"],  # channels used to find blink ICs (no EOG channels)
    "heog_proxy": ["F8", "F7"],  # bipolar pair used to find horizontal eye movement ICs
    "eog_threshold": 0.5,  # absolute correlation between an IC and a proxy channel
    "epoch_duration": 2.0,  # seconds
    "autoreject": {  # bad epochs (autoreject defaults): grids searched by cross-validation
        "n_interpolate": [1, 4, 32],  # maximum number of channels interpolated in an epoch
        "consensus": [i / 10 for i in range(11)],  # proportion of bad channels above which an epoch is dropped
    },
    "max_prop_rejected": 0.5,  # recordings with more rejected epochs are excluded from the features
    "references": {"average": "average", "mastoids": ["TP9", "TP10"], "csd": "csd"},  # TP9/TP10 as mastoid proxies
    "csd": {"lambda2": 1e-5, "stiffness": 4},  # current source density (surface Laplacian), MNE defaults
    "specparam": {  # spectral parameterization (FOOOF) settings
        "freq_range": [2, 40],  # avoids the edges of the band-pass filter
        "peak_width_limits": [1, 12],  # lower limit = 2x the frequency resolution (0.5 Hz)
        "max_n_peaks": 6,
        "min_peak_height": 0.05,  # log10 power above the aperiodic component
        "aperiodic_mode": "fixed",  # no knee
    },
    "alpha_peak_range": [7, 14],  # Hz, range in which the alpha peak is searched
    "embedding": {  # estimation of the time-delay embedding parameters (NeuroKit2)
        "delay_method": "fraser1986",  # first local minimum of the mutual information
        "delay_max": 50,  # samples (200 ms at 250 Hz)
        "dimension_delay": 7,  # samples (28 ms at 250 Hz): fixed, the median optimal delay of the pilot
        "dimension_max": 10,  # false nearest neighbours computed for m = 1 to dimension_max
    },
    "complexity": {  # complexity indices, with the fixed delay
        "window_length": 8,  # s, non-overlapping windows of consecutive clean epochs (chosen from complexity_by_length())
        "dimension": 4,  # start of the plateau of the FNN curve at all lengths (40 participants; m = 5 until 2026-11-03, see AGENTS.md)
        "tolerance": 0.51,  # x SD (sample and approximate entropy): the optimum for the window length and dimension (40 participants, embedding_by_length())
        # x SD, values tried (maximum of approximate entropy): 0.04 apart where the optima fell in the pilot (0.48-0.84,
        # by length and dimension), further apart outside, where the curve only needs its shape. The maximum is refined
        # between them (apen_maximum()), which gives the medians of a grid of 0.02 steps within 0.01 SD at a third of the cost
        "tolerance_values": [0.08, 0.2, 0.3, 0.38, 0.44, 0.48, 0.52, 0.56, 0.6, 0.64, 0.68, 0.72, 0.76, 0.8, 0.84, 0.88, 0.94, 1.02, 1.12],
        "cd_radius": 16,  # number of radii (correlation dimension): same values as the default (64) at half the cost
        "higuchi_kmax": 10,  # fixed (NeuroKit2's default optimizes it for each signal)
        "dfa_scales": [10, 50],  # samples, range of the 8 log-spaced scales: fixed, as the default range grows with length
        # Differential entropy estimator: fixed, as the default ("auto") switches from Ebrahimi to Vasicek above 1000
        # samples (between the 4- and 6-s windows), and their biases differ; Ebrahimi's is about constant over 2-10 s
        "diffen_method": "ebrahimi",
        # Increment entropy resolution: the largest that leaves fewer possible words than vectors, with m = 5 in 8-s windows
        # (4^5 = 1024 for ~1970 vectors) and with m = 4 in 2-s windows (4^4 for ~480). With the default (4), 95-98% of the
        # words are unique with m = 5, so that IncrEn is about log2(N) / (m - 1). Unlike 0 (the signs only), it keeps the
        # size of the increments (whether it exceeds the SD of the vector), which sets IncrEn apart from ordinal indices
        "incren_q": 1,
        # Number of classes of dispersion and symbolic dynamic entropy, the largest that leaves fewer possible words than
        # vectors in all windows (as incren_q): c^m for DispEn (4^5 = 1024 for ~1970 vectors with m = 5 at 8 s, 4^4 = 256
        # for ~480 with m = 4 at 2 s), c^(m + 1) for SyDyEn, whose words are a state and the symbol that follows it (3^6 =
        # 729, 3^5 = 243). With the default (6), DispEn has 6^4 = 1296 possible words for ~480 vectors in 2-s windows
        "dispen_c": 4,
        "sydyen_c": 3,
        # Multiscale entropy: sample entropy of the coarse-grained signal at scales 1-20 (Costa et al., 2005; NeuroKit2's
        # default in 8-s windows, whose coarsest series keeps 100 samples), fixed at all lengths, with its usual dimension
        # and tolerance (x SD of the window, the same at all scales): m = 4 is too many for 100-sample series
        "mse_scales": 20,
        "mse_dimension": 2,
        "mse_tolerance": 0.2,
        # Largest Lyapunov exponent: NeuroKit2's default method ("makowski") is undefined in most EEG windows (62% of 8-s
        # windows), as the divergence curve levels off within 2-4 samples, leaving no linear part to fit
        "lle_method": "rosenstein1993",
        # Indices added on 2026-11-05 (complexity_added(), see indices.md): the functions audited in NeuroKit2 cd5d9c1 and
        # a8fa749, and the indices of the parsimonious selection of Makowski et al. (2022) not computed yet. Settings that
        # would otherwise change with the window length are fixed, as for DFA: the bin sizes of SDA (powers of 2 that
        # leave at least 8 bins in 1-s windows; NeuroKit2's default goes up to half the signal), and the scales of
        # multiscale weighted permutation entropy (those of MSEn), with its dimension of 2022 (NeuroKit2's default).
        # The corrected conditional entropy keeps NeuroKit2's defaults: patterns of up to 10 samples, 6 levels
        "sda_scales": [1, 2, 4, 8, 16],
        "mswpen_dimension": 3,
    },
    "by_length": {  # how the parameters (embedding_by_length()) and the indices (complexity_by_length()) depend on length
        # s, of consecutive clean epochs: the same for both, as the parameters must match the length. 16 s is the reference
        # of the convergence, and 1 s (half an epoch) the short end of the comparison of short and long windows (2-10 s
        # until 2026-11-04)
        "lengths": [1, 2, 4, 6, 8, 12, 16],
        "channels": ["Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8", "T7", "C3", "Cz", "C4", "T8", "P7", "P3", "Pz", "P4", "P8", "O1", "O2"],  # 10-20 system (slow)
        "dimensions": [4, 5],  # compared: floor of the FNN curve in 2-s and in >= 6-s windows (pilot)
        # Dimensions of the indices (complexity_by_length()): the chosen one only since 2026-11-04 (4 and 5 before, whose
        # values at 2-10 s are in the run of 2026-11-03), which halves the cost; the parameters keep both (above)
        "index_dimensions": [4],
        # x SD, for each dimension and length: the median optimal tolerance (maximum of approximate entropy), since it
        # depends on both. 2-8 s: the pilot's (embedding_by_length() in 3 windows per length). 1, 12 and 16 s (2026-11-04):
        # extrapolated from the medians of 60 participants at 2-10 s, linear in log(length) (residuals <= 0.005 SD), to be
        # checked against the estimates of the run (approximate entropy is within 5% of its maximum over ~0.2 SD). The
        # usual 0.2 SD, a heuristic, is no longer computed for comparison (LengthR02_ columns until the run of 2026-11-04)
        "tolerances": {4: [0.75, 0.66, 0.58, 0.54, 0.50, 0.47, 0.43], 5: [0.94, 0.84, 0.74, 0.70, 0.66, 0.62, 0.58]},
    },
    # Fuzzy entropy (complexity_fuzzy(), 2026-11-25; rules.md, rule 3b): the membership of a pair of centred embedded
    # vectors is exp(-(d / w)^n), with d their Chebyshev distance and w the width (NeuroKit2's tolerance r = w^n).
    # Read only by complexity_fuzzy() and fuzzy_rcmse_indices() (the tier functions take the width of their tier,
    # tier_indices.medium.fuzzy_width)
    "fuzzy": {
        "exponent": 2,  # n of the index (Chen et al., 2007); the others are computed for the sensitivity
        "exponents": [1, 2, 3],
        # x SD, for each exponent and length (s): the pilot's median maximum of fuzzy approximate entropy (m = 4; 20
        # pre-battery recordings, CSD and mastoids, 2026-11-25) at 2 and 8 s, extrapolated linearly in log(length) to
        # the other lengths of by_length, rounded to 0.01 SD. To be checked against the calibration sample's own
        # estimates (Tolerance_MaxFuzzyApEn_), as rule 3b says
        "widths": {
            1: {1: 0.23, 2: 0.20, 4: 0.17, 6: 0.15, 8: 0.14, 12: 0.12, 16: 0.11},
            2: {1: 0.40, 2: 0.35, 4: 0.30, 6: 0.28, 8: 0.25, 12: 0.23, 16: 0.20},
            3: {1: 0.46, 2: 0.40, 4: 0.35, 6: 0.31, 8: 0.29, 12: 0.26, 16: 0.23},
        },
        # x SD, widths of the fuzzy approximate entropy curves: 0.02 apart where the pilot's optima fell (0.11-0.46 by
        # exponent and length), further apart outside. The maximum is refined between them (apen_maximum())
        "width_values": [0.04, 0.06, 0.08, 0.10, 0.12, 0.14, 0.16, 0.18, 0.20, 0.22, 0.24, 0.26, 0.28, 0.30, 0.32, 0.35, 0.38, 0.41, 0.44, 0.48, 0.52, 0.60, 0.70, 0.85, 1.00],
        "bin": 0.002,  # x SD, bins of the distances for the curves (within 2e-4 of NeuroKit2's values, of 0.03-1)
    },
    # Tiers of indices (2026-11-05): against 16-s windows, the indices fall in three tiers by the length from which they
    # order the participants as the longest windows do (short: 1-2 s; medium: 4-8 s; long: 12 s or more, or never: the
    # indices that estimate a distribution), and the plateau of the false-neighbour curves moves with the length (m = 3
    # at 1 s, 4 at 2-8 s, 5 from 12 s on). Each tier is to be computed at its own length, with the parameters of that
    # length, estimated from the signal (never chosen from the behaviour of the indices, which would be circular).
    # Stage 1 (embedding_tiers(), complexity_tiers()): the parameters at longer lengths, for the long tier, and the
    # tolerance of m = 3 at 1 s; and the indices that need no dimension or tolerance at the longer lengths. Stage 2
    # (complexity_long_tier(), 2026-11-05): the tiers are computed in windows of 2, 8 and 16 s (the user's decision:
    # the length where all the indices of the short and medium tiers converge, and, for the long tier, which has no
    # convergence length (it moves with the reference: 24 and 32 s), a convention that keeps its reliability and
    # most of the recording). The plateau is at m = 4 at 2 and 8 s, whose indices are in complexity_by_length(), and
    # at m = 5 at 16 s, so stage 2 is the indices of the long tier that use the embedding, with m = 5 at 16 s.
    # Read only by these functions
    "tiers": {
        # s: a 3-min recording gives a median of 7 and 5 windows (1-7 and 1-5; 18 of 240 recordings have fewer than 3 at
        # 32 s), so longer windows would leave too few
        "lengths": [24, 32],
        "dimensions": [4, 5, 6],  # tolerance at the longer lengths: the plateau, at m = 5 in 76% of the channels at 16 s, may move on
        "short_length": 1,  # s, where the plateau starts at m = 3 (97% of the channels), whose tolerance is not estimated by embedding_by_length()
        "short_dimension": 3,
        # Stage 2: the long tier at 16 s, with the start of the plateau there (m = 5 in 76% of the channels, 92% of the
        # recording-average curves; its optimal tolerance, 0.60 SD, is used by none of these indices). Its indices that
        # use the embedding (the others, e.g. differential entropy, take no dimension, and are in complexity_by_length())
        "long_length": 16,
        "long_dimension": 5,
        "long_indices": ["CD", "DistrEn"],
    },
    # The complexity indices of the study (tier_short(), tier_medium(), tier_long()): each index at the length of its
    # tier, with the delay (embedding.dimension_delay), dimension and tolerance estimated at that length, in all
    # channels. The tiers and their parameters are those the rules of rules.md give on the calibration sample (the
    # first 108 participants; tiers.R, 2026-11-24): an index is in the tier of the shortest length from which the
    # lower bound of the bootstrap interval of its convergence against 16-s windows (worst reference, m = 4) is above
    # 0.90 up to 12 s, at 1-2 s (short), 4-8 s (medium) or later or never (long), and each tier is computed at the
    # longest such length of its indices; the delay is kept at 7 samples (the medians are 7 at all three lengths), the
    # dimension is the most frequent start of the plateau of the false-neighbour curves, and the tolerance the median
    # maximum of approximate entropy at that length and dimension. The tolerance is only used by sample, approximate
    # and Kolmogorov entropy (all medium), and the dimension by the indices of the embedding. An output of RQA or
    # MFDFA (e.g., RQAE_Determinism) is in the tier of its own convergence. Until 2026-11-24, the tiers were those
    # found on the first 60 participants with rho >= 0.95 (2026-11-05), with which the tier features of the
    # calibration sample were computed: AvEn, CoSiEn, DT and SlopEn were medium, CD, CREn, DiffEn and FSI long, and
    # the short tolerance 0.67. Fuzzy entropy and RCMSEn (2026-11-25), added after the calibration data were in, are
    # in the tiers the same rules give them (FuzzyEn medium, RCMSEn short), FuzzyEn with n = 2 and the width estimated
    # at 8 s (rule 3b). Barnett's fLZc and Schartner's LZs are short (convergence from 1 s, as LZC): 47, 23 and 10 indices
    "tier_indices": {
        "short": {
            "length": 2,
            "dimension": 4,  # 99.6% of the channels
            "tolerance": 0.68,
            "indices": [
                "AttEn", "AvEn", "BubbEn", "CJS", "CoSiEn", "DFA", "DT", "FC", "FI", "HFD", "Hjorth",
                "HjorthMobility", "Hurst", "IncrEn", "KFD", "LL", "LLE", "LZC", "LZs", "MFDFA_Mean", "MFDFA_Peak",
                "MIG", "MSWPEn", "NCCE", "NLD", "PFD", "PLZC", "PSDFD", "PermEn", "PhasEn", "RCMSEn",
                "RQAE_Determinism", "RQAE_DiagRec", "RQAE_Divergence", "RQAE_L", "RQAE_Laminarity",
                "RQAE_TrappingTime", "RQAE_W", "RR", "RangEn", "RatEn", "SDA", "SFD", "SVDEn", "SlopEn", "WPEn", "fLZc",
            ],
        },
        "medium": {
            "length": 8,
            "dimension": 4,  # 93.5% of the channels
            "tolerance": 0.51,
            # x SD, the width of fuzzy entropy with n = 2 (PARAMS["fuzzy"]["exponent"]): the median maximum of fuzzy
            # approximate entropy at 8 s in the calibration sample (0.260; rule 3b), which the tier functions use
            "fuzzy_width": 0.26,
            "indices": [
                "AngEn", "ApEn", "CCE", "CD", "CPEn", "CREn", "CWPEn", "DiffEn", "DispEn", "FSI", "FuzzyEn", "K2En",
                "KLEn", "MFDFA_Asymmetry", "MFDFA_Increment", "MFDFA_Width", "MSEn", "MSEnR", "RQAE_VMax", "RQAE_WEn",
                "SampEn", "SpEn", "SyDyEn",
            ],
        },
        "long": {
            "length": 16,
            "dimension": 5,  # 76% of the channels (m = 4 with a threshold of 10%)
            "tolerance": 0.60,
            "indices": [
                "DistrEn", "EnofEn", "GridEn", "MFDFA_Fluctuation", "MFDFA_Max", "PowEn", "RotAsym", "Trev", "UDB",
                "WE",
            ],
        },
    },
    # The catch22 time-series descriptors (catch22_features()), external markers of the structure: in the windows of
    # the medium tier (8 s), where the descriptors of the distribution and the autocorrelation are estimated on enough
    # samples (2,000) and a 3-min recording still gives about 22 windows
    "catch22": {"window_length": 8},
}

# Type of each complexity index (NeuroKit2's families), the prefix of its column (<Type>_<index>[_<output>]), as
# index_types in 3_structure.qmd. The outputs of RQA and MFDFA take the type of their function
INDEX_TYPES = {
    **dict.fromkeys(
        ["SampEn", "ApEn", "K2En", "PermEn", "WPEn", "CPEn", "BubbEn", "IncrEn", "DispEn", "SyDyEn", "SlopEn", "SVDEn",
         "CoSiEn", "RangEn", "KLEn", "DistrEn", "AngEn", "PhasEn", "GridEn", "DiffEn", "PowEn", "CREn", "SpEn", "AttEn",
         "RatEn", "EnofEn", "AvEn", "MSEn", "MSEnR", "CWPEn", "WE", "CCE", "NCCE", "MSWPEn", "FuzzyEn", "RCMSEn"],
        "Entropy",
    ),
    **dict.fromkeys(["FI", "FSI", "MIG", "FC"], "Information"),
    **dict.fromkeys(["CD", "HFD", "KFD", "PFD", "DFA", "MFDFA", "Hurst", "SDA", "PSDFD", "NLD", "LL", "SFD"], "Fractal"),
    **dict.fromkeys(
        ["LZC", "Hjorth", "HjorthMobility", "LLE", "RQAE", "PLZC", "CJS", "RR", "DT", "Trev", "UDB", "RotAsym", "fLZc",
         "LZs"],
        "Complexity",
    ),
}

BANDS = {"Delta": (1, 4), "Theta": (4, 8), "Alpha": (8, 13), "Beta": (13, 30), "Gamma": (30, 45)}
BIDS_ENTITIES = {"sub": "participant_id", "ses": "session", "task": "task", "acq": "acquisition", "run": "run"}
BIDS_CHANNEL_TYPES = {"EEG": "eeg", "EOG": "eog", "VEOG": "eog", "HEOG": "eog", "ECG": "ecg", "EMG": "emg", "TRIG": "stim"}
EEG_EXTENSIONS = [".edf", ".bdf", ".vhdr", ".set", ".fif"]
DATA = Path(__file__).resolve().parents[1] / "data"

# How to load the datasets whose files do not follow the defaults (keyed by the name of the BIDS root, i.e., the
# OpenNeuro accession). Saved in the params.json of their outputs and epochs cache, so that the other datasets'
# caches stay valid
DATASETS = {
    # PREDICT (Study 4): each file starts with a calibration (eye movements, jaw clench), and the eyes-closed rest is
    # between two markers (rest_segment()). The sidecars give the reference as "common": it is FCz (actiCAP slim, 63
    # channels; FC1, FC2 and Fz have the smallest amplitude), added back as in the Dortmund recordings
    "ds005486": {"segment": "Comment/Start/End", "online_reference": "FCz"},
}


# =============================================================================
# Loading
# =============================================================================
def is_recording(name):
    return "_eeg." in name and Path(name).suffix in EEG_EXTENSIONS


def recording_prefix(name):
    return name[: name.rindex("_eeg")]


def find_local_recordings(bids_root, n_subjects=None, sessions=None):
    """Find the recordings of a local BIDS dataset (of the given sessions only, if any)."""
    files = sorted(f for f in Path(bids_root).glob("sub-*/**/eeg/*") if is_recording(f.name))
    subjects = sorted({f.relative_to(bids_root).parts[0] for f in files})[:n_subjects]
    files = [f for f in files if f.relative_to(bids_root).parts[0] in subjects and (not sessions or set(sessions) & set(f.parts))]
    return [{"name": f.name, "path": f} for f in files]


def find_remote_recordings(dataset, n_subjects=None, sessions=None):
    """Find the recordings of an OpenNeuro dataset, with the files needed to process each one."""
    keys, _ = list_subject_files(dataset, n_subjects, sessions)
    folders = {}
    for key, size in keys:
        folders.setdefault(key.rsplit("/", 1)[0], []).append((key, size))
    recordings = []
    for folder, files in folders.items():
        for key, _ in files:
            name = key.rsplit("/", 1)[1]
            if is_recording(name):
                prefix = f"{folder}/{recording_prefix(name)}_"
                recordings.append({"name": name, "key": key, "files": [(k, s) for k, s in files if k.startswith(prefix)]})
    return sorted(recordings, key=lambda r: r["key"])


def parse_entities(path):
    found = dict(re.findall(r"([a-z]+)-([a-zA-Z0-9]+)", path.name))
    entities = {name: found[key] for key, name in BIDS_ENTITIES.items() if key in found}
    entities["participant_id"] = f"sub-{entities['participant_id']}"
    return entities


def rest_segment(raw, marker):
    """Start and end (s) of the rest in a recording that has other parts before it (DATASETS): the longest span
    between two consecutive markers, or between the last marker and the end of the recording (when its end marker
    is missing). In PREDICT, 436 of the 445 recordings have exactly two markers; in the others, a marker is missing
    or repeated (e.g., a restarted rest)."""
    onsets = np.sort(raw.annotations.onset[raw.annotations.description == marker] - raw.first_time)
    if len(onsets) == 0:
        raise ValueError(f"No '{marker}' marker")
    bounds = [*onsets, raw.times[-1]]
    return max(zip(bounds[:-1], bounds[1:]), key=lambda span: span[1] - span[0])


def brainvision_header(path, folder):
    """The header of a BrainVision recording, or, when it names its data or marker file otherwise than the files
    next to it are named, a copy in `folder` that names them by their absolute path (the data folder is left as it
    is). In PREDICT, the headers of sub-054 and sub-055 (day 0) name the files as they were before their BIDS
    renaming (e.g., `sub-054_sub-054_date-20210505ses-00_task-rest_eeg.eeg`). MNE only reads the header when it
    opens the recording, so the copy can be deleted once the recording is open."""
    text = path.read_text(encoding="latin-1")  # Round-trips any byte
    fixed = text
    for key, suffix in (("DataFile", ".eeg"), ("MarkerFile", ".vmrk")):
        named = re.search(rf"^{key}=([^\r\n]*)", text, re.M)
        if named and not (path.parent / named.group(1).strip()).exists() and path.with_suffix(suffix).exists():
            fixed = fixed.replace(named.group(0), f"{key}={path.with_suffix(suffix).resolve().as_posix()}")
    if fixed == text:
        return path
    copy = Path(folder) / path.name
    copy.write_text(fixed, encoding="latin-1")
    return copy


def load_raw(path, bids_root, task):
    """Load a recording, keep EEG channels, and add back the reference channel if needed.

    For a dataset with a rest segment (DATASETS), only the part that preprocess() keeps is read: some recordings
    are at 25 kHz (~4 GB in double precision, for the whole file).
    """
    prefix = path.name[: path.name.rindex("_eeg")]
    dataset = DATASETS.get(Path(bids_root).name, {})

    # Metadata (with BIDS inheritance from a top-level task sidecar)
    meta = {}
    for f in [Path(bids_root) / f"task-{task}_eeg.json", path.with_name(f"{prefix}_eeg.json")]:
        if f.exists():
            meta.update(json.loads(f.read_text(encoding="utf-8")))

    with tempfile.TemporaryDirectory() as folder:
        header = brainvision_header(path, folder) if path.suffix == ".vhdr" else path
        raw = mne.io.read_raw(header, preload="segment" not in dataset, verbose=False)
    channels_file = path.with_name(f"{prefix}_channels.tsv")
    if channels_file.exists():
        types = pd.read_csv(channels_file, sep="\t").set_index("name")["type"].str.upper()
        mapping = {ch: BIDS_CHANNEL_TYPES.get(t, "misc") for ch, t in types.items() if ch in raw.ch_names}
        raw.set_channel_types(mapping, on_unit_change="ignore", verbose=False)
    raw.pick("eeg")

    # Keep only channels with a known position (needed for interpolation)
    montage = mne.channels.make_standard_montage(PARAMS["montage"])
    positions = {ch.lower(): ch for ch in montage.ch_names}
    raw.drop_channels([ch for ch in raw.ch_names if ch.lower() not in positions])

    if "segment" in dataset:
        start, end = rest_segment(raw, dataset["segment"])
        needed = 2 * PARAMS["crop_edges"] + PARAMS["max_duration"]
        if end - start < needed:  # e.g., a single marker that ends the rest (its start marker missing)
            raise ValueError(f"The rest lasts {end - start:.1f} s, less than {needed:.0f} s")
        raw.crop(start, start + needed).load_data(verbose=False)

    # Add back the online reference channel (flat) so that it is recovered by re-referencing
    reference = positions.get(str(dataset.get("online_reference", meta.get("EEGReference", ""))).strip().lower())
    if reference is not None and reference.lower() not in [ch.lower() for ch in raw.ch_names]:
        mne.add_reference_channels(raw, reference, copy=False)
    raw.set_montage(montage, match_case=False, verbose=False)
    return raw, reference


# =============================================================================
# Preprocessing
# =============================================================================
def detect_bad_channels(raw, exclude=()):
    """Flag channels with outlying amplitude (similar to the PREP 'deviation' criterion).

    The amplitude is a robust SD (IQR-based, so less affected by blinks) computed after a
    temporary median reference (so that channels near the online reference are not flagged).
    """
    data = raw.get_data()
    data = data - np.median(data, axis=0)
    q75, q25 = np.percentile(data, [75, 25], axis=1)
    amplitude = np.log(0.7413 * (q75 - q25) + 1e-20)
    mad = 1.4826 * np.median(np.abs(amplitude - np.median(amplitude)))
    z = (amplitude - np.median(amplitude)) / mad
    return [ch for ch, zi in zip(raw.ch_names, z) if np.abs(zi) > PARAMS["bad_channel_z"] and ch not in exclude]


def remove_ocular_artifacts(raw):
    """Remove ICs correlated with EOG proxies (there are no EOG channels).

    Blinks are captured by frontopolar channels (e.g., Fp1, Fp2) and horizontal eye
    movements by a virtual bipolar channel between lateral frontal channels (F8 - F7).
    """
    proxied = raw.copy()
    proxies = [ch for ch in PARAMS["veog_proxies"] if ch in raw.ch_names]
    if all(ch in raw.ch_names for ch in PARAMS["heog_proxy"]):
        anode, cathode = PARAMS["heog_proxy"]
        mne.set_bipolar_reference(proxied, anode, cathode, ch_name="HEOG", drop_refs=False, copy=False, verbose=False)
        proxies.append("HEOG")
    if not proxies:
        return []

    ica = mne.preprocessing.ICA(n_components=PARAMS["ica_n_components"], method="fastica", random_state=42, max_iter="auto")
    ica.fit(raw, verbose=False)
    exclude, _ = ica.find_bads_eog(proxied, ch_name=proxies, threshold=PARAMS["eog_threshold"], measure="correlation", verbose=False)
    ica.apply(raw, exclude=exclude, verbose=False)
    return exclude


def preprocess(raw, reference=None):
    qc = {}
    tmin = PARAMS["crop_edges"]
    tmax = min(raw.times[-1] - PARAMS["crop_edges"], tmin + PARAMS["max_duration"])
    raw.crop(tmin, tmax)
    qc["duration"] = round(float(raw.times[-1]), 2)

    raw.filter(PARAMS["l_freq"], PARAMS["h_freq"], h_trans_bandwidth=PARAMS["h_trans_bandwidth"], verbose=False)
    raw.resample(PARAMS["sfreq"], verbose=False)

    bads = detect_bad_channels(raw, exclude=[reference])
    qc["n_bad_channels"] = len(bads)
    qc["bad_channels"] = ";".join(bads)
    if bads:
        raw.info["bads"] = bads
        raw.interpolate_bads(reset_bads=True, verbose=False)

    raw.set_eeg_reference("average", projection=False, verbose=False)

    qc["n_ica_excluded"] = len(remove_ocular_artifacts(raw))

    epochs = mne.make_fixed_length_epochs(raw, duration=PARAMS["epoch_duration"], preload=True, verbose=False)
    qc["n_epochs"] = len(epochs)
    epochs, qc["prop_interpolated"] = repair_epochs(epochs, bads)
    qc["prop_epochs_rejected"] = round(1 - len(epochs) / qc["n_epochs"], 3)
    return epochs, qc


def repair_epochs(epochs, bads=()):
    """Repair or drop bad epochs with autoreject (Jas et al., 2017).

    A peak-to-peak threshold is learned for each channel by cross-validation, so that it adapts
    to the amplitude of each recording and channel. In each epoch, the bad channels are
    interpolated, unless there are too many, in which case the epoch is dropped. Also returns
    the proportion of interpolated channels in the kept epochs, since interpolated signals are
    smoother than the original ones (which matters for complexity indices). Which channel was
    interpolated in which kept epoch is kept in the metadata of the epochs (one column per
    channel), for signal_quality(); the channels interpolated for the whole recording (bad
    channels) count in every epoch.
    """
    ar = AutoReject(**PARAMS["autoreject"], random_state=42, n_jobs=1, verbose=False)
    epochs, log = ar.fit_transform(epochs, return_log=True)
    interpolated = log.labels[~log.bad_epochs] == 2  # (kept epochs, channels)
    metadata = pd.DataFrame(interpolated, columns=log.ch_names).assign(**{ch: True for ch in bads if ch in log.ch_names})
    with mne.utils.use_log_level("warning"):
        epochs.metadata = metadata
    return epochs, round(float(interpolated.mean()), 3)


def rereference(epochs, reference):
    """Re-reference the (average-referenced) clean epochs. Reference channels are dropped.

    "csd" computes the current source density (surface Laplacian, in V/m²), which is
    reference-free and attenuates the activity spread by volume conduction.
    """
    if reference == "average":
        return epochs
    if reference == "csd":
        return mne.preprocessing.compute_current_source_density(epochs.copy(), **PARAMS["csd"], verbose=False)
    epochs = epochs.copy().set_eeg_reference(reference, verbose=False)
    return epochs.drop_channels(reference)


# =============================================================================
# Features
# =============================================================================
# Each feature function takes the clean epochs and returns a DataFrame indexed by
# channel, with one column per feature. Columns starting with "QC_" are fit diagnostics.
def compute_psd(epochs):
    """Power spectrum (µV²/Hz) of each channel: one Welch window per epoch, averaged across epochs."""
    n_times = len(epochs.times)
    psd = epochs.compute_psd(method="welch", fmin=PARAMS["l_freq"], fmax=PARAMS["h_freq"], n_fft=n_times, verbose=False)
    return psd.get_data().mean(axis=0) * 1e12, psd.freqs  # (n_channels, n_freqs)


def band_power(epochs):
    """Absolute (log10 µV²) and relative power in each frequency band."""
    power, freqs = compute_psd(epochs)
    df = freqs[1] - freqs[0]
    total = power.sum(axis=1) * df

    out = {}
    for band, (low, high) in BANDS.items():
        mask = (freqs >= low) & (freqs < high)
        absolute = power[:, mask].sum(axis=1) * df
        out[f"Freqband_Power_{band}"] = np.log10(absolute)
        out[f"Freqband_RelPower_{band}"] = absolute / total
    return pd.DataFrame(out, index=pd.Index(epochs.ch_names, name="channel"))


def spectral_parameters(epochs):
    """Aperiodic (1/f) component and alpha peak, from spectral parameterization (FOOOF).

    The power spectrum is modelled as an aperiodic component (offset and exponent, in
    log10 µV²) plus Gaussian peaks. The alpha peak is the largest peak in the alpha range,
    described by its frequency, power (above the aperiodic component) and bandwidth.
    When there is no alpha peak, its power is 0 and its frequency and bandwidth are NaN.
    """
    # Imported here so that the parallel workers also silence fooof's announcement of its
    # renaming to specparam (2.0), and its global change of the warning filters
    with warnings.catch_warnings(record=True):
        from fooof import FOOOFGroup
        from fooof.analysis import get_band_peak_fg

    power, freqs = compute_psd(epochs)
    settings = {k: v for k, v in PARAMS["specparam"].items() if k != "freq_range"}
    fg = FOOOFGroup(**settings, verbose=False)
    fg.fit(freqs, power, freq_range=PARAMS["specparam"]["freq_range"])

    r2 = fg.get_params("r_squared")
    alpha = get_band_peak_fg(fg, PARAMS["alpha_peak_range"])  # (n_channels, [frequency, power, bandwidth])
    out = {
        "Freqspec_Aperiodic_Offset": fg.get_params("aperiodic_params", "offset"),
        "Freqspec_Aperiodic_Exponent": fg.get_params("aperiodic_params", "exponent"),
        "Freqspec_AlphaPeak_Frequency": alpha[:, 0],
        "Freqspec_AlphaPeak_Power": np.where(np.isnan(alpha[:, 1]) & ~np.isnan(r2), 0, alpha[:, 1]),
        "Freqspec_AlphaPeak_Bandwidth": alpha[:, 2],
        "QC_SpecParam_R2": r2,
        "QC_SpecParam_Error": fg.get_params("error"),
    }
    return pd.DataFrame(out, index=pd.Index(epochs.ch_names, name="channel"))


def estimate(function, signal, **kwargs):
    """Optimal embedding parameter and its info (NeuroKit2), or NaN when none is found."""
    try:
        return function(signal, **kwargs)
    except (ValueError, IndexError):  # e.g., no false neighbours at any dimension
        return np.nan, {}


# The complexity indices and their parameters are computed in windows of consecutive clean
# epochs (so that none spans a rejected epoch), each standardized.
def window_starts(epochs, length):
    """First epoch of the non-overlapping windows of `length` seconds that cover the
    recording, and the number of epochs per window. Windows shorter than an epoch split each
    clean epoch: their start is a fraction of an epoch (e.g., 12.5), and n is below 1."""
    n = length / PARAMS["epoch_duration"]
    if n < 1:
        per_epoch = round(1 / n)
        return [i + j / per_epoch for i in range(len(epochs)) for j in range(per_epoch)], 1 / per_epoch
    n = round(n)
    runs = np.split(np.arange(len(epochs)), np.where(np.diff(epochs.selection) != 1)[0] + 1)
    return [run[i] for run in runs for i in range(0, len(run) - n + 1, n)], n


def window(data, start, n):
    """Signals of the window of n epochs starting at `start` (epochs end to end), standardized.
    A fractional start or n (windows shorter than an epoch) selects part of an epoch."""
    first = int(start)
    signals = data[first : int(np.ceil(start + n))].transpose(1, 0, 2).reshape(data.shape[1], -1)
    offset = round((start - first) * data.shape[2])
    signals = signals[:, offset : offset + round(n * data.shape[2])]
    return (signals - signals.mean(axis=1, keepdims=True)) / signals.std(axis=1, ddof=1, keepdims=True)


def window_epoch(epochs, start):
    """Index in the recording (counting rejected epochs) of the first epoch of a window, plus the
    fraction of the epoch before it for windows shorter than an epoch (e.g., 12.5)."""
    first = int(start)
    return epochs.selection[first] + (start - first)


def signal_quality(epochs):
    """Signal quality of each channel, as features (Quality_), to test whether the complexity
    indices or their clusters track noise rather than brain activity.

    - Quality_Interpolated: proportion of the kept epochs in which the channel was interpolated
      (by autoreject, or for the whole recording as a bad channel). An interpolated signal is a
      weighted average of its neighbours, so it is smoother.
    - Quality_Kurtosis: kurtosis of the signal (median across epochs): transients left after
      cleaning (e.g., electrode pops, residual blinks).
    - Quality_AmplitudeVariability: SD across epochs of the log10 amplitude (SD) of the signal:
      bursts and drifts of amplitude (non-stationarity).
    - Quality_RejectedEpochs: proportion of rejected epochs of the recording (the same for all
      channels).
    """
    data = epochs.get_data()  # (n_epochs, n_channels, n_times)
    interpolated = epochs.metadata  # Set by repair_epochs(): one column per channel, True where interpolated
    out = {
        "Quality_Interpolated": [
            interpolated[ch].mean() if interpolated is not None and ch in interpolated else np.nan for ch in epochs.ch_names
        ],
        "Quality_Kurtosis": np.median(kurtosis(data, axis=2), axis=0),
        "Quality_AmplitudeVariability": np.log10(data.std(axis=2, ddof=1)).std(axis=0, ddof=1),
        "Quality_RejectedEpochs": 1 - len(epochs) / len(epochs.drop_log),
    }
    return pd.DataFrame(out, index=pd.Index(epochs.ch_names, name="channel"))


def delay_curve(epochs):
    """Curve the delay is chosen from, for each delay (in samples): QC_MI_tau<delay>.

    The mutual information between the signal and its delayed version (the delay is its first
    local minimum, see embedding_features()), in the windows of the complexity indices,
    averaged across windows like a Welch spectrum. It shows whether the minimum is well
    defined, which the delay alone cannot. It is a separate function so that it is cached on
    its own: about 1 min of CPU per reference.
    """
    settings = PARAMS["embedding"]
    data = epochs.get_data()  # (n_epochs, n_channels, n_times)
    starts, n = window_starts(epochs, PARAMS["complexity"]["window_length"])
    curves = np.full((len(starts), data.shape[1], settings["delay_max"]), np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # including the mean of channels without a curve
        for i, start in enumerate(starts):
            for j, signal in enumerate(window(data, start, n)):
                try:
                    _, info = nk.complexity_delay(
                        signal, delay_max=settings["delay_max"], method=settings["delay_method"], silent=True
                    )
                    curves[i, j] = info["Scores"]
                except (ValueError, IndexError):
                    pass
        curves = np.nanmean(curves, axis=0)  # (n_channels, delays)
    columns = [f"QC_MI_tau{tau}" for tau in range(1, settings["delay_max"] + 1)]
    return pd.DataFrame(curves, index=pd.Index(epochs.ch_names, name="channel"), columns=columns)


def apen_curves(signal, delay, dimensions, r_range):
    """Approximate entropy for each tolerance in r_range (sorted) and each dimension, as the
    scores of nk.complexity_tolerance(method="maxApEn") (uncorrected ApEn; the same within
    1e-12), but 5-10 times faster: NeuroKit2 counts the neighbours of each vector again for
    each tolerance, whereas here the Chebyshev distances between embedded vectors are computed
    once (those at m + 1 are those at m and the new coordinate) and the neighbours within all
    the tolerances are counted at once. Returns {dimension: scores}."""
    x = np.asarray(signal, dtype=float)
    k = len(r_range)

    def phi(d):  # Mean log proportion of vectors within each r (inclusive, as KDTree.query_radius)
        n = len(d)
        first = np.searchsorted(r_range, d, side="left")  # Index of the smallest r >= each distance
        counts = np.bincount((first + np.arange(n)[:, None] * (k + 1)).ravel(), minlength=n * (k + 1))
        return np.mean(np.log(counts.reshape(n, k + 1).cumsum(axis=1)[:, :k] / n), axis=0)

    phis, d = {}, None
    for m in range(1, max(dimensions) + 2):
        n = len(x) - (m - 1) * delay
        coord = x[(m - 1) * delay : (m - 1) * delay + n]
        new = np.abs(coord[:, None] - coord[None, :])
        d = new if d is None else np.maximum(d[:n, :n], new)
        if m in dimensions or m - 1 in dimensions:
            phis[m] = phi(d)
    return {m: np.abs(phis[m] - phis[m + 1]) for m in dimensions}


def apen_maximum(r_range, scores):
    """Tolerance at which approximate entropy is maximal, refined between the values tried: the
    vertex of the parabola through the maximum and its two neighbours (the grid is coarse)."""
    scores = np.asarray(scores, dtype=float)
    if not np.isfinite(scores).any():
        return np.nan
    i = int(np.nanargmax(scores))
    if i in (0, len(scores) - 1):
        return r_range[i]
    (x0, x1, x2), (y0, y1, y2) = r_range[i - 1 : i + 2], scores[i - 1 : i + 2]
    a = (x2 * (y1 - y0) + x1 * (y0 - y2) + x0 * (y2 - y1)) / ((x0 - x1) * (x0 - x2) * (x1 - x2))
    b = (x2**2 * (y0 - y1) + x1**2 * (y2 - y0) + x0**2 * (y1 - y2)) / ((x0 - x1) * (x0 - x2) * (x1 - x2))
    return -b / (2 * a) if a < 0 else r_range[i]  # A flat top (or a missing neighbour) has no vertex


def embedding_by_length(epochs):
    """Optimal delay, dimension and tolerance of the embedding in windows of increasing length.

    The estimates depend on the length of the signal: the dimension and the tolerance because,
    with more points, neighbours are closer and finer (noisier) structure is resolved, and the
    delay at least through its noise. The lengths and the windows are those of
    complexity_by_length() (all the non-overlapping windows of consecutive clean epochs, so that
    none spans a rejected epoch, QC_Windows_<length>s), since the parameters of an index must
    match the length it is computed on, and each window is standardized. For each length, the
    median across windows of: the optimal delay (in samples), the FNN dimension (with the fixed
    delay, as for the complexity indices) and its curve (QC_FNN_<length>s_m<m>), and, for each
    dimension compared, the tolerance at which approximate entropy is maximal
    (Tolerance_MaxApEn_m<m>_<length>s, see apen_maximum()), that maximum
    (QC_ApEnMax_m<m>_<length>s) and the curve (QC_ApEn_m<m>_<length>s_r<100 r>, rounded to limit
    the size of features.csv). This is slow, so only the channels of the 10-20 system are used
    (about 15 min of CPU per reference, half of it for the dimension and the delay).
    """
    by_length = PARAMS["by_length"]
    return embedding_at_lengths(epochs, by_length["lengths"], by_length["dimensions"])


def embedding_at_lengths(epochs, lengths, dimensions, delay_and_dimension=True):
    """The parameters of embedding_by_length() at the given lengths, with the tolerance of the
    given dimensions, in the channels of the 10-20 system. Without delay_and_dimension, only the
    tolerance (and neither QC_Windows_<length>s), e.g., for another dimension at a length that
    embedding_by_length() already covers."""
    settings = PARAMS["embedding"]
    epochs = epochs.copy().pick([ch for ch in PARAMS["by_length"]["channels"] if ch in epochs.ch_names])
    r_range = np.array(PARAMS["complexity"]["tolerance_values"])
    data = epochs.get_data()  # (n_epochs, n_channels, n_times)
    delay_name = f"Delay_{settings['delay_method'].capitalize()}"
    out = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # including the median of windows without an estimate
        for length in lengths:
            starts, n = window_starts(epochs, length)
            delays = np.full((len(starts), data.shape[1]), np.nan)
            fnn_dimensions = delays.copy()
            curves = np.full((*delays.shape, settings["dimension_max"]), np.nan)
            tolerances = {m: delays.copy() for m in dimensions}
            apen = {m: np.full((*delays.shape, len(r_range)), np.nan) for m in dimensions}
            for i, start in enumerate(starts):
                for j, signal in enumerate(window(data, start, n)):
                    if delay_and_dimension:
                        delays[i, j], _ = estimate(
                            nk.complexity_delay, signal, delay_max=settings["delay_max"], method=settings["delay_method"], silent=True
                        )
                        fnn_dimensions[i, j], info = estimate(
                            nk.complexity_dimension,
                            signal,
                            delay=settings["dimension_delay"],
                            dimension_max=settings["dimension_max"],
                            method="fnn",
                        )
                        curves[i, j] = info.get("f3", np.nan)
                    scores = apen_curves(signal, settings["dimension_delay"], dimensions, r_range)
                    for m in dimensions:
                        tolerances[m][i, j] = apen_maximum(r_range, scores[m])
                        apen[m][i, j] = scores[m]
            if delay_and_dimension:
                out[f"{delay_name}_{length}s"] = np.nanmedian(delays, axis=0)
                out[f"Dimension_FNN_{length}s"] = np.nanmedian(fnn_dimensions, axis=0)
                out[f"QC_Windows_{length}s"] = len(starts)
                out.update({f"QC_FNN_{length}s_m{m}": v for m, v in enumerate(np.nanmedian(curves, axis=0).T, start=1)})
            for m in dimensions:
                out[f"Tolerance_MaxApEn_m{m}_{length}s"] = np.nanmedian(tolerances[m], axis=0)
                out[f"QC_ApEnMax_m{m}_{length}s"] = np.nanmedian(np.nanmax(apen[m], axis=2), axis=0)
                curve = np.nanmedian(apen[m], axis=0).round(4)  # (channels, tolerances)
                out.update({f"QC_ApEn_m{m}_{length}s_r{round(r * 100)}": v for r, v in zip(r_range, curve.T)})
    return pd.DataFrame(out, index=pd.Index(epochs.ch_names, name="channel"))


def embedding_tiers(epochs):
    """Stage 1 of the tiers (PARAMS["tiers"]): the parameters of embedding_by_length() at the
    longer lengths of the long tier (delay, false-neighbour curve, and the tolerance of each
    dimension in tiers["dimensions"]), and the tolerance of the dimension of the plateau at the
    short length (m = 3 at 1 s), which embedding_by_length() does not estimate. The columns are
    named as those of embedding_by_length(). Slow (the longest windows), like it: about as long
    as embedding_by_length() at 1-16 s (estimated: its cost per recording grows with the sum of
    the lengths, 56 s against 49 s, and the tolerance of a third dimension adds little)."""
    tiers = PARAMS["tiers"]
    long = embedding_at_lengths(epochs, tiers["lengths"], tiers["dimensions"])
    short = embedding_at_lengths(epochs, [tiers["short_length"]], [tiers["short_dimension"]], delay_and_dimension=False)
    return pd.concat([long, short], axis=1)


def index_value(function, *args):
    """Value of a complexity index, or NaN when it is undefined (e.g., no matches) or fails."""
    try:
        value = function(*args)
    except Exception:  # one failing index should not lose the recording
        return np.nan
    return value if np.isfinite(value) else np.nan


def index_values(function, outputs, *args):
    """Values of the given outputs of a complexity function that returns several (e.g., RQA), from
    one call, or NaN for those that are undefined or when it fails."""
    try:
        values = function(*args)
    except Exception:
        return dict.fromkeys(outputs, np.nan)
    return {k: float(values[k]) if np.isfinite(values[k]) else np.nan for k in outputs}


def multiscale_entropy(signal, rescaled=False, refined=False):
    """Multiscale entropy (Costa et al., 2002): sample entropy of the coarse-grained signal at
    scales 1 to mse_scales, summarized as NeuroKit2's index (the area under the curve divided by
    the range of the scales), or NaN when the entropy of one of its scales is undefined (e.g., no
    matches in the short coarse-grained series of 2-s windows): NeuroKit2 leaves these scales
    out, so that the index would average different scales in different windows.

    The standard version (Costa's) keeps the tolerance of the window (mse_tolerance x its SD) at
    all scales. Coarse-graining lowers the SD of the series, so that this tolerance grows relative
    to it at coarse scales, where the entropy then tracks the power of the slow frequencies (in the
    pilot's 8-s windows, rho = 0.67-0.88 with relative delta and theta power at scales 15-20).
    With rescaled=True, the tolerance is mse_tolerance x the SD of each coarse-grained series
    (Nikulin & Brismar, 2004; Kosciessa et al., 2020).

    With refined=True (2026-11-25), the refined composite version (RCMSEn; Wu et al., 2014): at
    each scale, the matches of the coarse-grained series starting at each of the first `scale`
    samples are pooled before the logarithm, so that it is defined in more short windows (with
    the tolerance of the window, as the standard version)."""
    settings = PARAMS["complexity"]
    m, r = settings["mse_dimension"], settings["mse_tolerance"]
    if refined and rescaled:
        raise ValueError("The rescaled refined composite version is not implemented")
    if not rescaled:
        method = "RCMSEn" if refined else "MSEn"
        mse, info = nk.entropy_multiscale(signal, scale=settings["mse_scales"], dimension=m, tolerance=r, method=method)
        return mse if np.isfinite(info["Value"]).all() else np.nan
    scales = np.arange(1, settings["mse_scales"] + 1)
    values = []
    for scale in scales:
        coarse = nk.complexity_coarsegraining(signal, scale=scale, method="nonoverlapping")
        if len(coarse) <= m + 1:  # Too short for two templates at m + 1 (as NeuroKit2)
            return np.nan
        values.append(nk.entropy_sample(coarse, delay=1, dimension=m, tolerance=r * np.std(coarse, ddof=1))[0])
    values = np.asarray(values, dtype=float)
    if not np.isfinite(values).all():
        return np.nan
    return np.trapezoid(values, x=scales) / (scales[-1] - scales[0])


def fuzzy_window(signal, dimension, widths, curves=False):
    """Fuzzy entropy (FuzzyEn; Chen et al., 2007) for each exponent n of `widths` ({n: width}), as
    NeuroKit2's entropy_fuzzy(signal, delay, dimension, tolerance=width^n, n=n), from the Chebyshev
    distances between the centred embedded vectors, computed once for all exponents: the mean of
    each vector is removed, and each pair of vectors is weighed by the membership
    exp(-(d / width)^n) of its distance d. The memberships are computed in single precision (twice
    as fast) and summed in double precision, which gives NeuroKit2's values within 1e-6. Returns
    {"n<n>": FuzzyEn}.

    With curves, also fuzzy approximate entropy (FuzzyApEn, NeuroKit2's entropy_fuzzy(...,
    approximate=True)) at each width of PARAMS["fuzzy"]["width_values"] for each exponent of
    PARAMS["fuzzy"]["exponents"], from the same distances, binned (PARAMS["fuzzy"]["bin"]), so that
    all widths cost about one pass: {"curve_n<n>": values} and the width at which it is maximal,
    refined as for approximate entropy ({"max_n<n>": width}; apen_maximum())."""
    delay = PARAMS["embedding"]["dimension_delay"]
    x = np.asarray(signal, dtype=float)
    distances = {}
    for m in (dimension, dimension + 1):
        embedded = nk.complexity_embedding(x, delay=delay, dimension=m)
        embedded = embedded - embedded.mean(axis=1, keepdims=True)
        distances[m] = scipy.spatial.distance.cdist(embedded, embedded, "chebyshev")

    def mean_similarity(d, width, n):  # Mean membership of the pairs of distinct vectors (the diagonal is 1)
        s = d.astype(np.float32)
        s /= np.float32(width)
        power = s.copy() if n > 1 else s
        for _ in range(n - 1):  # integer powers by products, much faster than np.power
            power *= s
        np.negative(power, out=power)
        np.exp(power, out=power)
        return (power.sum(dtype=np.float64) - len(power)) / (len(power) * (len(power) - 1))

    out = {}
    for n, width in widths.items():
        # Sample entropy's templates at m: the first N - m delay vectors (those that exist at m + 1)
        phi = mean_similarity(distances[dimension][:-delay, :-delay], width, n)
        out[f"n{n}"] = -np.log(mean_similarity(distances[dimension + 1], width, n) / phi)
    if curves:
        settings = PARAMS["fuzzy"]
        grid, exponents, size = np.array(settings["width_values"]), settings["exponents"], settings["bin"]

        def phi(d):  # Mean log proportion of similar vectors (the vector itself included), for each n and width
            rows = len(d)
            n_bins = int(d.max() / size) + 1
            index = (d / size).astype(np.int64)
            np.fill_diagonal(index, n_bins)  # The vector itself: an extra bin, dropped (its membership is 1)
            index += (np.arange(rows) * (n_bins + 1))[:, None]
            counts = np.bincount(index.ravel(), minlength=rows * (n_bins + 1)).reshape(rows, n_bins + 1)[:, :n_bins]
            centres = (np.arange(n_bins) + 0.5) * size
            kernel = np.exp(-((centres[:, None] / np.tile(grid, len(exponents))) ** np.repeat(exponents, len(grid))))
            return np.log((1 + counts @ kernel) / rows).mean(axis=0).reshape(len(exponents), len(grid))

        apen = phi(distances[dimension]) - phi(distances[dimension + 1])
        for n, scores in zip(exponents, apen):
            out[f"curve_n{n}"] = scores
            out[f"max_n{n}"] = apen_maximum(grid, scores)
    return out


def tier_setting(signal, key):
    """A setting of the tier whose windows have the length of `signal` (PARAMS["tier_indices"])."""
    length = round(len(signal) / PARAMS["sfreq"])
    return next(tier[key] for tier in PARAMS["tier_indices"].values() if tier["length"] == length)


# Outputs of recurrence quantification analysis (RQA) and multifractal DFA (MFDFA) kept as indices,
# from their check in the 8-s windows of the 40 local pilot recordings (2026-11-04, see indices.md):
# all but those that are constant (the recurrence rate, fixed at 1%), functions of other outputs
# (DeteRec = Determinism / recurrence rate, LamiDet = Laminarity / Determinism), near-duplicates
# (rho >= 0.98 across windows: LEn of L, VEn of TrappingTime) or unreliable (split-half <= 0.57,
# against >= 0.79 for the others: WMax, which is about the length of the window, and the Max and
# Delta of the singularity spectrum)
RQA_OUTPUTS = ["Determinism", "L", "Divergence", "Laminarity", "TrappingTime", "VMax", "W", "WEn", "DiagRec"]
MFDFA_OUTPUTS = ["Width", "Peak", "Mean", "Asymmetry", "Fluctuation", "Increment"]


# Epoch-level feature functions instead return a DataFrame indexed by channel and epoch (its
# index in the recording, counting rejected epochs). Their median across epochs is added to
# the channel-level features.
def complexity_by_length(epochs):
    """Complexity indices in windows of increasing length, to choose the window length.

    The windows are made of consecutive clean epochs, so that none spans a rejected epoch, and
    cover the recording without overlapping: the total amount of data is about the same for all
    lengths, and only the length of the windows differs. Each window is standardized (the
    correlation dimension fails on signals in volts), and the indices use the fixed delay and
    each dimension in PARAMS["by_length"]["index_dimensions"]. Sample, approximate and Kolmogorov
    entropy use the optimal tolerance of each dimension and length (by_length["tolerances"]).
    Multiscale entropy has its own dimension, tolerance and scales. RQA (with two
    distances) and MFDFA give several indices each (RQA_OUTPUTS, MFDFA_OUTPUTS).
    Epoch-level function: each row is a window, indexed by its first epoch, so that the values
    of each window are in features_epochs.csv.gz and their median across windows in
    features.csv. Columns are Length_<index>_<length>s, or Length_<index>_m<dimension>_<length>s.
    This is slow, so only the channels of the 10-20 system are used (about 20 min of CPU per
    reference with the 37 indices at 2-10 s and m = 4 and 5; about 30 min estimated with the
    lengths of 1-16 s, RQA and MFDFA and m = 4 only), mostly for the indices that compare all the pairs of
    vectors (e.g., RQA, angular and range entropy, the correlation dimension, sample and
    approximate entropy), whose cost per recording grows with the window length.
    """
    by_length = PARAMS["by_length"]
    parameters = {  # (dimension, tolerance) of the indices of the embedding at each length
        length: [(m, by_length["tolerances"][m][k]) for m in by_length["index_dimensions"]] for k, length in enumerate(by_length["lengths"])
    }
    return complexity_in_windows(epochs, parameters)


def complexity_indices():
    """The complexity indices of complexity_by_length(), by what they take, as functions of a
    standardized window: (tolerant, embedded, others, embedded_outputs, other_outputs, outputs).
    Keep one index per line ('"<name>": lambda ...'), which time_indices.py reads."""
    settings = PARAMS["complexity"]
    delay = PARAMS["embedding"]["dimension_delay"]
    dfa_scales = np.unique(np.geomspace(*settings["dfa_scales"], 8).astype(int))
    tolerant = {  # Indices that also take a tolerance (in SD, as the windows have an SD of 1): function(signal, dimension, r)
        "SampEn": lambda x, m, r: nk.entropy_sample(x, delay=delay, dimension=m, tolerance=r)[0],
        "ApEn": lambda x, m, r: nk.entropy_approximate(x, delay=delay, dimension=m, tolerance=r)[0],
        "K2En": lambda x, m, r: nk.entropy_kolmogorov(x, delay=delay, dimension=m, tolerance=r)[0],
    }
    embedded = {  # Other indices of the embedded signal: function(signal, dimension)
        "PermEn": lambda x, m: nk.entropy_permutation(x, delay=delay, dimension=m)[0],
        "WPEn": lambda x, m: nk.entropy_permutation(x, delay=delay, dimension=m, weighted=True)[0],
        "CPEn": lambda x, m: nk.entropy_permutation(x, delay=delay, dimension=m, conditional=True)[0],
        "BubbEn": lambda x, m: nk.entropy_bubble(x, delay=delay, dimension=m)[0],
        "IncrEn": lambda x, m: nk.entropy_increment(x, delay=delay, dimension=m, q=settings["incren_q"])[0],  # increments of consecutive samples
        "DispEn": lambda x, m: nk.entropy_dispersion(x, delay=delay, dimension=m, c=settings["dispen_c"])[0],
        "SyDyEn": lambda x, m: nk.entropy_symbolicdynamic(x, delay=delay, dimension=m, c=settings["sydyen_c"])[0],
        "SlopEn": lambda x, m: nk.entropy_slope(x, delay=delay, dimension=m)[0],
        "SVDEn": lambda x, m: nk.entropy_svd(x, delay=delay, dimension=m)[0],
        "CoSiEn": lambda x, m: nk.entropy_cosinesimilarity(x, delay=delay, dimension=m)[0],  # tolerance on the angle (0-1): 0.2
        "RangEn": lambda x, m: nk.entropy_range(x, delay=delay, dimension=m)[0],  # tolerance on the range distance (0-1): 0.2
        "KLEn": lambda x, m: nk.entropy_kl(x, delay=delay, dimension=m)[0],
        "DistrEn": lambda x, m: nk.entropy_distribution(x, delay=delay, dimension=m)[0],
        "AngEn": lambda x, m: nk.entropy_angular(x, delay=delay, dimension=m)[0],
        "FI": lambda x, m: nk.fisher_information(x, delay=delay, dimension=m)[0],
        "CD": lambda x, m: nk.fractal_correlation(x, delay=delay, dimension=m, radius=settings["cd_radius"])[0],
        "LLE": lambda x, m: nk.complexity_lyapunov(x, delay=delay, dimension=m, method=settings["lle_method"])[0],  # per sample
    }
    others = {
        "PhasEn": lambda x: nk.entropy_phase(x, delay=delay)[0],  # the delay, but no dimension
        "GridEn": lambda x: nk.entropy_grid(x, delay=delay)[0],  # the delay, but no dimension
        "DiffEn": lambda x: nk.entropy_differential(x, method=settings["diffen_method"])[0],
        "PowEn": lambda x: nk.entropy_power(x)[0],
        "CREn": lambda x: nk.entropy_cumulativeresidual(x)[0],
        "FSI": lambda x: nk.fishershannon_information(x)[0],
        "SpEn": lambda x: nk.entropy_spectral(x, sampling_rate=PARAMS["sfreq"])[0],
        "AttEn": lambda x: nk.entropy_attention(x)[0],
        "RatEn": lambda x: nk.entropy_rate(x)[0],
        "EnofEn": lambda x: nk.entropy_ofentropy(x)[0],
        "MSEn": lambda x: multiscale_entropy(x),  # its own dimension, tolerance and scales
        "MSEnR": lambda x: multiscale_entropy(x, rescaled=True),  # the tolerance rescaled to each coarse-grained series
        "HFD": lambda x: nk.fractal_higuchi(x, k_max=settings["higuchi_kmax"])[0],
        "KFD": lambda x: nk.fractal_katz(x)[0],
        "PFD": lambda x: nk.fractal_petrosian(x)[0],
        "DFA": lambda x: nk.fractal_dfa(x, scale=dfa_scales)[0],
        "LZC": lambda x: nk.complexity_lempelziv(x)[0],
        "Hjorth": lambda x: nk.complexity_hjorth(x)[0],
        # The other outputs of the indices are kept when they are indices of their own (for the structure of the
        # indices), but not Hjorth's activity (the variance: constant in standardized windows), the Kolmogorov count
        # of LZC (LZC x n / log2(n): the same at a fixed length), the intercepts of HFD and LLE (fit parameters), the
        # excess entropy of RatEn and the reverse dispersion entropy (rho = -0.99 and -0.98 with RatEn and DispEn across
        # 8-s windows), the gridded distribution rate of GridEn (1 in most windows), the Fisher information of FSI
        # (FSI / PowEn) or the four entropies of AttEn (its components)
        "HjorthMobility": lambda x: nk.complexity_hjorth(x)[1]["Mobility"],
        "AvEn": lambda x: nk.entropy_ofentropy(x)[1]["AvEn"],  # average entropy of the windows of EnofEn
    }
    # Functions with several outputs (one call for all): function(signal[, dimension]) -> {output: value}, in
    # columns Length_<name>_<output>[_m<dimension>]_<length>s. RQA is computed at a recurrence rate of 1% (the
    # default tolerance), with the Euclidean distance (the default). The Chebyshev distance of sample, approximate
    # and Kolmogorov entropy (RQAC, until 2026-11-06), with which a recurrence at m + 1 is a match of sample
    # entropy, gave the same indices (rho = 0.99-1.00 across windows but VMax and the divergence, 0.90-0.94, and
    # the same convergence and reliability within 0.01 with 60 participants), so it was dropped (indices.md)
    embedded_outputs = {
        "RQAE": lambda x, m: nk.complexity_rqa(x, delay=delay, dimension=m, distance="euclidean")[0].iloc[0],
    }
    other_outputs = {
        "MFDFA": lambda x: nk.fractal_dfa(x, scale=dfa_scales, multifractal=True)[0].iloc[0],  # the scales of DFA
    }
    outputs = {"RQAE": RQA_OUTPUTS, "MFDFA": MFDFA_OUTPUTS}
    return tolerant, embedded, others, embedded_outputs, other_outputs, outputs


def complexity_in_windows(epochs, parameters, unembedded=True, indices=None, all_channels=False):
    """The complexity indices in all the windows of each length (the keys of `parameters`), in the
    channels of the 10-20 system (or all, with all_channels): the indices of the embedding with
    each (dimension, tolerance) in parameters[length] (the tolerance is only used by sample,
    approximate and Kolmogorov entropy), and, with unembedded, those that take no dimension (with
    the fixed delay for phase and grid entropy). Epoch-level: one row per channel and window
    (indexed by its first epoch), with columns Length_<index>[_<output>][_m<dimension>]_<length>s
    (see complexity_by_length()). `indices`: those of complexity_indices() (default), of
    added_indices(), or a selection of them (selected_indices())."""
    tolerant, embedded, others, embedded_outputs, other_outputs, outputs = indices or complexity_indices()
    if not all_channels:
        epochs = epochs.copy().pick([ch for ch in PARAMS["by_length"]["channels"] if ch in epochs.ch_names])
    data = epochs.get_data()  # (n_epochs, n_channels, n_times)
    rows = {}  # (channel, first epoch): values of the windows of all lengths starting there
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for length, dimensions in parameters.items():
            starts, n = window_starts(epochs, length)
            for start in starts:
                for channel, x in zip(epochs.ch_names, window(data, start, n)):
                    row = rows.setdefault((channel, window_epoch(epochs, start)), {})
                    if unembedded:
                        row.update({f"Length_{name}_{length}s": index_value(f, x) for name, f in others.items()})
                        for name, f in other_outputs.items():
                            row.update({f"Length_{name}_{o}_{length}s": v for o, v in index_values(f, outputs[name], x).items()})
                    for m, r in dimensions:
                        row.update({f"Length_{name}_m{m}_{length}s": index_value(f, x, m, r) for name, f in tolerant.items()})
                        row.update({f"Length_{name}_m{m}_{length}s": index_value(f, x, m) for name, f in embedded.items()})
                        for name, f in embedded_outputs.items():
                            values = index_values(f, outputs[name], x, m)
                            row.update({f"Length_{name}_{o}_m{m}_{length}s": v for o, v in values.items()})
    # The index is built directly, so that a recording without a window of these lengths (e.g., no run of
    # 12 clean epochs for 24 s) gives an empty table rather than an error (sub-061, 2026-11-06)
    index = pd.MultiIndex.from_tuples(list(rows), names=["channel", "epoch"])
    return pd.DataFrame(list(rows.values()), index=index)


def added_indices():
    """The complexity indices added on 2026-11-05 (complexity_added()), in the format of
    complexity_indices(): the univariate indices of the functions audited in NeuroKit2 cd5d9c1 and
    a8fa749, and the indices of the parsimonious selection of Makowski et al. (2022) not computed
    yet (CWPEn, line length, MSWPEn and the maximum of the MFDFA spectrum). Left out: the density
    fractal dimension (NeuroKit2's docstring calls it a work in progress) and the multifractal
    nonlinearity tMF (fractal_tmf(), very slow: 40 surrogates, each an MFDFA, about 7 times sample
    entropy per 8-s window, more than fuzzy entropy, left out for the same reason). Indices with several
    outputs that are indices of their own call their function once per output, as Hjorth's
    mobility (they are fast). Keep one index per line, as in complexity_indices()."""
    settings = PARAMS["complexity"]
    delay = PARAMS["embedding"]["dimension_delay"]
    dfa_scales = np.unique(np.geomspace(*settings["dfa_scales"], 8).astype(int))
    tolerant = {}
    embedded = {
        "CWPEn": lambda x, m: nk.entropy_permutation(x, delay=delay, dimension=m, weighted=True, conditional=True)[0],
        "PLZC": lambda x, m: nk.complexity_lempelziv(x, delay=delay, dimension=m, permutation=True)[0],
        "CJS": lambda x, m: nk.complexity_jensenshannon(x, delay=delay, dimension=m)[0],  # Jensen-Shannon statistical complexity
        "MIG": lambda x, m: nk.information_gain(x, delay=delay, dimension=m)[0],  # mean information gain (words of m symbols)
        "FC": lambda x, m: nk.information_gain(x, delay=delay, dimension=m)[1]["FC"],  # fluctuation complexity
    }
    others = {
        "Hurst": lambda x: nk.fractal_hurst(x, scale=dfa_scales)[0],  # R/S, corrected (Anis-Lloyd), with the scales of DFA
        "SDA": lambda x: nk.fractal_sda(x, scales=settings["sda_scales"])[0],
        "PSDFD": lambda x: nk.fractal_psdslope(x)[0],  # Voss (1988), from the slope of the power spectrum
        "NLD": lambda x: nk.fractal_nld(x)[0],  # uncorrected (the calibration curve was fitted on 30-sample windows)
        "LL": lambda x: nk.fractal_linelength(x)[0],
        "SFD": lambda x: nk.fractal_sevcik(x)[0],
        "RR": lambda x: nk.complexity_relativeroughness(x)[0],
        "DT": lambda x: nk.complexity_decorrelation(x)[0],  # decorrelation time (samples)
        "WE": lambda x: nk.entropy_wiener(x, sampling_rate=PARAMS["sfreq"])[1]["Log"],  # Wiener entropy: ln of the spectral flatness (about 0.001 in EEG)
        "Trev": lambda x: nk.complexity_irreversibility(x, delay=delay)[0],  # skewness of the increments
        "UDB": lambda x: nk.complexity_irreversibility(x, delay=delay)[1]["UpDownBalance"],  # ordinal contrasts (Bandt, 2023)
        "RotAsym": lambda x: nk.complexity_irreversibility(x, delay=delay)[1]["RotationalAsymmetry"],
        "CCE": lambda x: nk.entropy_correctedconditional(x, delay=delay)[0],  # corrected conditional entropy
        "NCCE": lambda x: nk.entropy_correctedconditional(x, delay=delay)[1]["NCCE"],
        "MSWPEn": lambda x: nk.entropy_multiscale(x, scale=settings["mse_scales"], dimension=settings["mswpen_dimension"], method="MSWPEn")[0],
    }
    embedded_outputs = {}
    other_outputs = {
        "MFDFA": lambda x: nk.fractal_dfa(x, scale=dfa_scales, multifractal=True)[0].iloc[0],  # Max, of the selection of 2022
    }
    outputs = {"MFDFA": ["Max"]}
    return tolerant, embedded, others, embedded_outputs, other_outputs, outputs


def complexity_added(epochs):
    """The indices of added_indices() (2026-11-05) at all the lengths of complexity_by_length(),
    with its dimensions (m = 4), and, for those that take no dimension, at the longer lengths of
    the tiers (as complexity_tiers()). A function of its own, so that the cached indices are not
    computed again. Epoch-level, with the columns of complexity_by_length()."""
    by_length = PARAMS["by_length"]
    parameters = {length: [(m, None) for m in by_length["index_dimensions"]] for length in by_length["lengths"]}
    parameters.update(dict.fromkeys(PARAMS["tiers"]["lengths"], []))
    return complexity_in_windows(epochs, parameters, indices=added_indices())


def complexity_tiers(epochs):
    """Stage 1 of the tiers (PARAMS["tiers"]): the indices of complexity_by_length() that take no
    dimension or tolerance, in the windows of the longer lengths of the long tier (most of the
    long tier: the indices of the distribution of the values, entropy of entropy and multifractal
    DFA). The indices of the embedding come in stage 2, with the dimension and tolerance estimated
    at these lengths by embedding_tiers(). Epoch-level, with the columns of complexity_by_length()."""
    return complexity_in_windows(epochs, dict.fromkeys(PARAMS["tiers"]["lengths"], []))


def complexity_long_tier(epochs):
    """Stage 2 of the tiers (PARAMS["tiers"]): the indices of the long tier that use the embedding,
    in 16-s windows with the dimension of the plateau there (m = 5; complexity_by_length() has
    them with m = 4). Fast (two indices at one length). Epoch-level, with the columns of
    complexity_by_length() (Length_<index>_m5_16s)."""
    tiers = PARAMS["tiers"]
    tolerant, embedded, others, embedded_outputs, other_outputs, outputs = complexity_indices()
    indices = ({}, {k: embedded[k] for k in tiers["long_indices"]}, {}, {}, {}, outputs)
    parameters = {tiers["long_length"]: [(tiers["long_dimension"], None)]}
    return complexity_in_windows(epochs, parameters, unembedded=False, indices=indices)


def fuzzy_rcmse_indices():
    """The indices added on 2026-11-25 (the user's request; left out on 2026-11-03 for their cost,
    indices.md), in the format of complexity_indices(), for the tier functions (selected_indices()):
    fuzzy entropy (FuzzyEn), with the exponent of the index (PARAMS["fuzzy"]["exponent"], n = 2) and
    the width estimated at the length of its tier (PARAMS["tier_indices"][<tier>]["fuzzy_width"];
    rules.md, rule 3b), and refined composite multiscale entropy (RCMSEn), with the scales, dimension
    and tolerance of multiscale entropy. complexity_fuzzy() computes FuzzyEn by length, with the three
    exponents and the curves of its width, and complexity_rcmse() RCMSEn. Keep one index per line."""
    n = PARAMS["fuzzy"]["exponent"]
    embedded = {
        "FuzzyEn": lambda x, m: fuzzy_window(x, m, {n: tier_setting(x, "fuzzy_width")})[f"n{n}"],  # the width of its tier
    }
    others = {
        "RCMSEn": lambda x: multiscale_entropy(x, refined=True),  # its own dimension, tolerance and scales, as MSEn
    }
    return {}, embedded, others, {}, {}, {}


def complexity_fuzzy(epochs):
    """Fuzzy entropy (FuzzyEn, 2026-11-25) in the windows of complexity_by_length() (the lengths
    of PARAMS["by_length"], its dimensions, the fixed delay, the channels of the 10-20 system), for
    each exponent n = 1, 2, 3 at the width of that length (PARAMS["fuzzy"]["widths"]), and, from
    the same distances, the estimate of its width (rules.md, rule 3b): the width at which fuzzy
    approximate entropy is maximal for each exponent, and its curve for the exponent of the index
    (n = 2). Epoch-level, as complexity_by_length(): Length_FuzzyEn_n<n>_m<m>_<length>s,
    Tolerance_MaxFuzzyApEn_n<n>_m<m>_<length>s and QC_FuzzyApEn_n2_m<m>_<length>s_w<100 width>
    (rounded to 4 decimals), whose medians across windows are the channel's values in features.csv.
    A function of its own, so that the cached indices are not computed again."""
    by_length, settings = PARAMS["by_length"], PARAMS["fuzzy"]
    epochs = epochs.copy().pick([ch for ch in by_length["channels"] if ch in epochs.ch_names])
    data = epochs.get_data()  # (n_epochs, n_channels, n_times)
    rows = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for length in by_length["lengths"]:
            widths = {n: settings["widths"][n][length] for n in settings["exponents"]}
            starts, n_epochs = window_starts(epochs, length)
            for start in starts:
                for channel, x in zip(epochs.ch_names, window(data, start, n_epochs)):
                    row = rows.setdefault((channel, window_epoch(epochs, start)), {})
                    for m in by_length["index_dimensions"]:
                        try:
                            values = fuzzy_window(x, m, widths, curves=True)
                        except Exception:  # one failing window should not lose the recording
                            values = {}
                        for n in settings["exponents"]:
                            value = values.get(f"n{n}", np.nan)
                            row[f"Length_FuzzyEn_n{n}_m{m}_{length}s"] = value if np.isfinite(value) else np.nan
                            row[f"Tolerance_MaxFuzzyApEn_n{n}_m{m}_{length}s"] = values.get(f"max_n{n}", np.nan)
                        curve = values.get(f"curve_n{settings['exponent']}", np.full(len(settings["width_values"]), np.nan))
                        for w, v in zip(settings["width_values"], np.round(curve, 4)):
                            row[f"QC_FuzzyApEn_n{settings['exponent']}_m{m}_{length}s_w{round(w * 100)}"] = v
    index = pd.MultiIndex.from_tuples(list(rows), names=["channel", "epoch"])
    return pd.DataFrame(list(rows.values()), index=index)


def complexity_rcmse(epochs):
    """Refined composite multiscale entropy (RCMSEn, 2026-11-25) in the windows of
    complexity_by_length() (its lengths, the channels of the 10-20 system). Epoch-level, with
    the columns of complexity_by_length() (Length_RCMSEn_<length>s). A function of its own, so
    that the cached indices are not computed again."""
    indices = ({}, {}, {"RCMSEn": fuzzy_rcmse_indices()[2]["RCMSEn"]}, {}, {}, {})
    return complexity_in_windows(epochs, dict.fromkeys(PARAMS["by_length"]["lengths"], []), indices=indices)


# The references of lz_shuffle_reference(), by (n, k). A plain dictionary rather than functools.lru_cache, whose
# wrapper joblib's workers cannot unpickle when make_features.py runs as a script (the combine failed so)
LZ_SHUFFLE_REFERENCES = {}


def lz_shuffle_reference(n, k):
    """Mean number of LZ76 words of shuffled copies of a binary sequence of n symbols with k 1s: any
    shuffle of such a sequence is a random arrangement of its k 1s, so that the reference of
    NeuroKit2's complexity_lempelziv(normalize="shuffle") only depends on n and k. Computed once for
    each (n, k), with NeuroKit2's number of copies and a seed of (n, k), and reused across windows,
    channels and references, which makes LZs about as fast as LZC (NeuroKit2 shuffles each window
    anew: 25-400 copies per window, 40-100 ms). In 108 EEG windows of 2-16 s, LZs with this
    reference and with NeuroKit2's shuffle agree within the noise of the shuffles (rho = 0.998-0.999,
    largest difference 0.003)."""
    if (n, k) not in LZ_SHUFFLE_REFERENCES:
        rng = np.random.default_rng([n, k])
        sequence = np.zeros(n, dtype=int)
        sequence[:k] = 1
        n_random = max(10, math.ceil(100_000 / n))  # NeuroKit2's default
        words = [nk.complexity_lempelziv(rng.permutation(sequence), symbolize=None, normalize=None)[0] for _ in range(n_random)]
        LZ_SHUFFLE_REFERENCES[(n, k)] = float(np.mean(words))
    return LZ_SHUFFLE_REFERENCES[(n, k)]


def lz_envelope(signal):
    """LZs (Schartner et al., 2015, 2017): the LZ76 complexity of the amplitude envelope (the modulus
    of the analytic signal of the window) binarized at its mean, normalized by shuffled copies of
    the binarized sequence (lz_shuffle_reference())."""
    envelope = np.abs(scipy.signal.hilbert(signal))
    symbols = (envelope > envelope.mean()).astype(int)  # as NeuroKit2's symbolize="mean"
    words = nk.complexity_lempelziv(symbols, symbolize=None, normalize=None)[0]
    return words / lz_shuffle_reference(len(symbols), int(symbols.sum()))


def lz_indices():
    """The Lempel-Ziv complexities of consciousness science, in the format of complexity_indices():
    Barnett's fLZc (the signal binarized at its median, normalized by the mean number of words of
    random sequences of the same length; at a fixed length, LZC at the median times a constant) and
    Schartner's LZs (lz_envelope()). Keep one index per line."""
    others = {
        "fLZc": lambda x: nk.complexity_lempelziv(x, symbolize="median", normalize="random")[0],  # as Barnett's fLZc
        "LZs": lambda x: lz_envelope(x),  # amplitude envelope binarized at its mean, normalized by shuffled copies
    }
    return {}, {}, others, {}, {}, {}


def complexity_lz(epochs):
    """fLZc and LZs (lz_indices()) in the windows of complexity_by_length() (its lengths, the channels
    of the 10-20 system). Epoch-level, with the columns of complexity_by_length()
    (Length_fLZc_<length>s, Length_LZs_<length>s). A function of its own, so that the cached indices
    are not computed again."""
    return complexity_in_windows(epochs, dict.fromkeys(PARAMS["by_length"]["lengths"], []), indices=lz_indices())


def tier_lz(epochs):
    """fLZc and LZs at the length of their tier (PARAMS["tier_indices"]), in all channels, as the tier
    functions compute them (complexity_tier()), with their columns (Complexity_fLZc, Complexity_LZs;
    the number of windows is that of the tier functions). A function of its own, so that the other
    indices of the tiers are not computed again."""
    names = set(lz_indices()[2])
    out = []
    for tier, settings in PARAMS["tier_indices"].items():
        selected = [name for name in settings["indices"] if name in names]
        if selected:
            values = complexity_tier(epochs, tier, indices=selected)
            out.append(values.drop(columns=f"QC_TierWindows_{settings['length']}s"))
    return pd.concat(out, axis=1) if out else pd.DataFrame(index=pd.Index(epochs.ch_names, name="channel"))


def selected_indices(names):
    """The indices of complexity_indices(), added_indices(), fuzzy_rcmse_indices() and lz_indices()
    whose names are in `names`, in their format. For the functions with several outputs (RQA, MFDFA),
    <function>_<output> selects that output, and the function is called once for all the selected ones."""
    selected = []
    for k, parts in enumerate(zip(complexity_indices(), added_indices(), fuzzy_rcmse_indices(), lz_indices())):
        merged = {key: value for part in parts for key, value in part.items()}
        if k == 5:  # outputs of each function: those of all, selected
            merged = {f: [o for part in parts for o in part.get(f, []) if f"{f}_{o}" in names] for f in merged}
        elif k in (3, 4):  # functions with several outputs: kept if one of their outputs is selected
            merged = {f: v for f, v in merged.items() if any(n.startswith(f"{f}_") for n in names)}
        else:
            merged = {f: v for f, v in merged.items() if f in names}
        selected.append(merged)
    found = set(selected[0]) | set(selected[1]) | set(selected[2]) | {f"{f}_{o}" for f, os in selected[5].items() for o in os}
    if set(names) - found:
        raise ValueError(f"Unknown indices: {sorted(set(names) - found)}")
    return tuple(selected)


def complexity_tier(epochs, tier, indices=None):
    """The complexity indices of a tier (PARAMS["tier_indices"]; or those of `indices`), in all the
    windows of its length and all channels, with its dimension and tolerance. Channel-level: the
    median across windows, in columns <Type>_<index>[_<output>] (INDEX_TYPES), and the number of
    windows (QC_TierWindows_<length>s)."""
    settings = PARAMS["tier_indices"][tier]
    length = settings["length"]
    windows = complexity_in_windows(
        epochs,
        {length: [(settings["dimension"], settings["tolerance"])]},
        indices=selected_indices(indices or settings["indices"]),
        all_channels=True,
    )
    # Reindexed on the channels, so that a recording without a window of this length has its channels
    # with 0 windows (and missing indices)
    out = windows.groupby(level="channel", sort=False).median().reindex(pd.Index(epochs.ch_names, name="channel"))
    names = pd.Index(out.columns, dtype=object).str.replace(r"^Length_(.+?)(_m\d+)?_\d+s$", r"\1", regex=True)
    out.columns = [f"{INDEX_TYPES[n.split('_')[0]]}_{n}" for n in names]
    n_windows = windows.groupby(level="channel", sort=False).size()
    out[f"QC_TierWindows_{length}s"] = n_windows.reindex(out.index, fill_value=0) if len(n_windows) else 0
    return out


def tier_short(epochs):
    """The short tier: indices that converge in 1-2 s, in 2-s windows (m = 4). About 30 min of CPU
    per recording (estimated), most of it for RQA."""
    return complexity_tier(epochs, "short")


def tier_medium(epochs):
    """The medium tier: indices that converge in 4-8 s, in 8-s windows (m = 4). The slowest (about
    1 h per recording, estimated): it has the indices that compare all the pairs of vectors (sample,
    approximate, Kolmogorov and angular entropy, part of RQA), whose cost grows with the length."""
    return complexity_tier(epochs, "medium")


def tier_long(epochs):
    """The long tier: indices of a distribution, which do not converge, in 16-s windows (m = 5)."""
    return complexity_tier(epochs, "long")


def embedding_features(epochs):
    """Features derived from the embedding parameters, in the windows of the complexity indices.

    The delay, dimension and tolerance are fixed for the population, but how each signal relates
    to them may itself be a feature. In each window of PARAMS["complexity"]["window_length"]
    (consecutive clean epochs, standardized, as for the complexity indices), with the fixed delay
    and dimension:

    - Embedding_Delay: the optimal delay (in samples): the first local minimum of the mutual
      information between the signal and its delayed version (Fraser & Swinney, 1986).
    - Embedding_FNN_Slope: the steepest slope of the false-neighbour curve up to the fixed
      dimension (log10 proportion per dimension), i.e., how sharply the embedding unfolds.
    - Embedding_FNN_Floor: the proportion of false neighbours left at the fixed dimension.
    - Embedding_Tolerance: the tolerance (in SD) at which approximate entropy is maximal (Lu et
      al., 2008), refined between the values tried (apen_maximum()).
    - Embedding_ApEnMax: that maximum.

    Values are medians across windows (QC_Windows). The curves the dimension and the tolerance
    are chosen from are also saved, as medians across windows: the proportion of false nearest
    neighbours for m = 1 to dimension_max (QC_FNN_m<m>), with NeuroKit2's FNN dimension
    (Dimension_FNN, a parameter estimate rather than a feature), and approximate entropy for each
    tolerance tried (QC_ApEn_r<100 r>, rounded to limit the size of features.csv). About 12 min of
    CPU per reference (64 channels).
    """
    settings = PARAMS["complexity"]
    delay, m = PARAMS["embedding"]["dimension_delay"], settings["dimension"]
    dimension_max = PARAMS["embedding"]["dimension_max"]
    r_range = np.array(settings["tolerance_values"])
    data = epochs.get_data()  # (n_epochs, n_channels, n_times)
    starts, n = window_starts(epochs, settings["window_length"])
    names = ["Embedding_Delay", "Embedding_FNN_Slope", "Embedding_FNN_Floor", "Embedding_Tolerance", "Embedding_ApEnMax", "Dimension_FNN"]
    values = {name: np.full((len(starts), data.shape[1]), np.nan) for name in names}
    fnn_curves = np.full((len(starts), data.shape[1], dimension_max), np.nan)
    apen = np.full((len(starts), data.shape[1], len(r_range)), np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # including log10(0) and the median of windows without an estimate
        for i, s in enumerate(starts):
            for j, x in enumerate(window(data, s, n)):
                values["Embedding_Delay"][i, j], _ = estimate(
                    nk.complexity_delay, x, delay_max=PARAMS["embedding"]["delay_max"], method=PARAMS["embedding"]["delay_method"], silent=True
                )
                values["Dimension_FNN"][i, j], info = estimate(nk.complexity_dimension, x, delay=delay, dimension_max=dimension_max, method="fnn")
                fnn = info.get("f3", np.full(dimension_max, np.nan))
                fnn_curves[i, j] = fnn
                slope = np.diff(np.log10(fnn[:m])).min()
                values["Embedding_FNN_Slope"][i, j] = slope if np.isfinite(slope) else np.nan
                values["Embedding_FNN_Floor"][i, j] = fnn[m - 1]
                apen[i, j] = apen_curves(x, delay, [m], r_range)[m]
                values["Embedding_Tolerance"][i, j] = apen_maximum(r_range, apen[i, j])
                values["Embedding_ApEnMax"][i, j] = np.nanmax(apen[i, j])
        out = pd.DataFrame({name: np.nanmedian(v, axis=0) for name, v in values.items()}, index=pd.Index(epochs.ch_names, name="channel"))
        fnn = pd.DataFrame(np.nanmedian(fnn_curves, axis=0), index=out.index, columns=[f"QC_FNN_m{d}" for d in range(1, dimension_max + 1)])
        apen = pd.DataFrame(np.nanmedian(apen, axis=0).round(4), index=out.index, columns=[f"QC_ApEn_r{round(r * 100)}" for r in r_range])
    out["QC_Windows"] = len(starts)
    return pd.concat([out, fnn, apen], axis=1)


def catch22_features(epochs):
    """The catch22 time-series descriptors (Lubba et al., 2019, with pycatch22), as external markers of the structure
    of the complexity indices (3_structure.qmd): 22 features selected from the more than 7,000 of hctsa (Fulcher et
    al., 2013) for their accuracy across time-series classification tasks and their low redundancy. They describe the
    distribution of the values, the autocorrelation, the spectrum, motifs and fluctuations; a few are close to
    complexity indices (e.g., entropy_pairs, an entropy of three-letter motifs; dfa; trev).

    In each window of PARAMS["catch22"]["window_length"] (consecutive clean epochs, standardized, as the complexity
    indices), in all channels; medians across windows (Catch22_<catch22's short name>, QC_Catch22Windows). The time
    scales (e.g., acf_timescale, stretch_high) are in samples. About 4 ms per 8-s window and channel."""
    import pycatch22  # Only needed here, so that the other functions run without it

    data = epochs.get_data()  # (n_epochs, n_channels, n_times)
    starts, n = window_starts(epochs, PARAMS["catch22"]["window_length"])
    names = pycatch22.catch22_all(np.sin(np.arange(100)), catch24=False, short_names=True)["short_names"]
    values = np.full((len(starts), data.shape[1], len(names)), np.nan)
    for i, s in enumerate(starts):
        for j, x in enumerate(window(data, s, n)):
            values[i, j] = pycatch22.catch22_all(x, catch24=False)["values"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # The median of a channel without windows
        out = pd.DataFrame(np.nanmedian(values, axis=0), index=pd.Index(epochs.ch_names, name="channel"), columns=[f"Catch22_{name}" for name in names])
    out["QC_Catch22Windows"] = len(starts)
    return out


FEATURES = [band_power, spectral_parameters, signal_quality, delay_curve, embedding_features, embedding_by_length, embedding_tiers, tier_short, tier_medium, tier_long, tier_lz, catch22_features]
EPOCH_FEATURES = [complexity_by_length, complexity_tiers, complexity_added, complexity_long_tier, complexity_fuzzy, complexity_rcmse, complexity_lz]


# =============================================================================
# Main
# =============================================================================
FEATURE_FUNCTIONS = {f.__name__: f for f in FEATURES + EPOCH_FEATURES}
IDENTIFIERS = [*BIDS_ENTITIES.values(), "reference", "channel", "epoch"]

# The parameters the clean epochs depend on (with the machine): an epochs cache made with others is refused, while
# the feature parameters can change without invalidating it
PREPROCESSING = [
    "crop_edges", "max_duration", "l_freq", "h_freq", "h_trans_bandwidth", "sfreq", "montage", "bad_channel_z",
    "ica_n_components", "veog_proxies", "heog_proxy", "eog_threshold", "epoch_duration", "autoreject", "max_prop_rejected",
]


def preprocess_recording(path, bids_root, entities):
    """Load and preprocess a recording: its clean epochs (None if it is excluded or fails) and its
    preprocessing information."""
    try:
        raw, reference = load_raw(path, bids_root, entities.get("task"))
        epochs, qc = preprocess(raw, reference)
    except Exception as e:
        return None, {**entities, "error": repr(e)}
    if qc["prop_epochs_rejected"] > PARAMS["max_prop_rejected"]:
        return None, {**entities, **qc, "error": "Too many rejected epochs"}
    return epochs, {**entities, **qc}


# The epochs cache (--epochs-cache) holds the clean epochs of each recording and their preprocessing
# information, so that all the functions of a recording use the same clean epochs, whichever job or
# node computes them: autoreject's interpolation differs slightly between machines (floating point),
# so that function passes run in parallel used slightly different epochs for some recordings. The
# signals are saved in double precision (exact), but the FIF format keeps the channel positions in
# single precision, which changes the CSD by ~1e-8 (relative): the job that preprocesses a recording
# therefore computes its features from the epochs read back from the cache, as the others do.
def read_cached_epochs(epochs_dir, prefix):
    """The cached clean epochs of a recording (None if it was excluded or failed) and its
    preprocessing information, or (None, None) when it is not cached."""
    qc_file, epochs_file = epochs_dir / f"{prefix}_qc.json", epochs_dir / f"{prefix}_epo.fif"
    if not qc_file.exists():
        return None, None
    qc = json.loads(qc_file.read_text())
    if "error" in qc:
        return None, qc
    if not epochs_file.exists():  # e.g., purged from the scratch space
        return None, None
    return mne.read_epochs(epochs_file, preload=True, verbose=False), qc


def cache_epochs(epochs_dir, prefix, epochs, qc):
    """Save the clean epochs of a recording (atomically, as the other cache files) and then its
    preprocessing information, so that a qc file without error means that the epochs are cached."""
    if epochs is not None:
        tmp = epochs_dir / f"{prefix}.{unique()}.tmp_epo.fif"  # MNE's naming convention (_epo.fif)
        epochs.save(tmp, fmt="double", overwrite=True, verbose=False)
        tmp.replace(epochs_dir / f"{prefix}_epo.fif")
    write_atomic(epochs_dir / f"{prefix}_qc.json", json.dumps(qc))


def rereferenced(epochs):
    """The clean epochs re-referenced to each reference: the same epochs for all, so that only the
    reference differs."""
    out = {}
    for name, ref in PARAMS["references"].items():
        if isinstance(ref, list) and not set(ref).issubset(epochs.ch_names):
            continue  # reference channels not available in this montage
        out[name] = rereference(epochs, ref)
    return out


def compute_feature(feature, referenced, entities):
    """A feature function for each reference: one row per reference and channel (and epoch, for the
    epoch-level features)."""
    dfs = []
    for name, epochs in referenced.items():
        df = FEATURE_FUNCTIONS[feature](epochs).reset_index()
        df.insert(0, "reference", name)
        dfs.append(df)
    df = pd.concat(dfs, ignore_index=True)
    for i, (name, value) in enumerate(entities.items()):
        df.insert(i, name, value)
    return df


def retry(function, *args, attempts=10, wait=30):
    """Call a function that reads the cache again after an I/O error: on Artemis, a node's Lustre
    client is sometimes evicted, and its reads then fail ("Cannot send after transport endpoint
    shutdown", errno 108) until it reconnects (four combines in a row on 2026-11-24)."""
    for attempt in range(attempts):
        try:
            return function(*args)
        except FileNotFoundError:
            raise
        except OSError:
            if attempt == attempts - 1:
                raise
            time.sleep(wait)


def combine(files):
    """Merge the cached features of a recording, per channel and per epoch.

    The channel-level features include the median of the epoch-level features across epochs.
    """
    channel, epochwise = [], []
    for file in files:
        df = retry(pd.read_csv, file)
        keys = [c for c in df.columns if c in IDENTIFIERS]
        df = df.set_index(keys)
        if "epoch" in keys:
            epochwise.append(df)
            channel.append(df.groupby(level=[k for k in keys if k != "epoch"], sort=False).median())
        else:
            channel.append(df)
    channel = pd.concat(channel, axis=1).copy().reset_index()  # copy() defragments (PerformanceWarning)
    return channel, pd.concat(epochwise, axis=1).reset_index() if epochwise else None


def process(recording, bids_root, cache_dir, features, epochs_dir=None, preprocess_only=False):
    """Process one recording (downloading it first if remote), or load its cached results.

    Each feature is cached in its own file as soon as it is computed, so that adding a feature
    only computes that one, and a task killed at its wall time only loses the one in flight
    (the cache files are written atomically: rerunning the same command resumes). Without an
    epochs cache, the recording is preprocessed again for the missing features (a few minutes).
    Failed or excluded recordings are cached too (their qc.json has an error) and not retried,
    except failed downloads. With preprocess_only, only the clean epochs are cached.
    """
    prefix = recording_prefix(recording["name"])
    cache_qc = cache_dir / f"{prefix}_qc.json"
    files = {feature: cache_dir / f"{prefix}_{feature}.csv" for feature in features}
    qc = json.loads(retry(cache_qc.read_text)) if retry(cache_qc.exists) else {}
    missing = [feature for feature, file in files.items() if not retry(file.exists)]
    if missing and "error" not in qc:
        entities = parse_entities(Path(recording["name"]))
        epochs, qc = read_cached_epochs(epochs_dir, prefix) if epochs_dir else (None, None)
        if qc is None:  # Not cached
            with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
                path = recording.get("path")
                if path is None:  # Remote: download to a temporary folder (deleted after preprocessing)
                    try:
                        for key, size in recording["files"]:
                            download(key, size, tmp)
                    except Exception as e:
                        return None, None, {**entities, "error": f"Download failed: {e!r}"}  # Not cached: retried next run
                    path = Path(tmp) / recording["key"]
                epochs, qc = preprocess_recording(path, bids_root, entities)
            if epochs_dir:
                cache_epochs(epochs_dir, prefix, epochs, qc)
                if epochs is not None:  # The epochs as read back, as by the jobs that will find them cached
                    epochs, _ = read_cached_epochs(epochs_dir, prefix)
        write_atomic(cache_qc, json.dumps(qc))
        if epochs is not None and not preprocess_only:
            referenced = rereferenced(epochs)
            for feature in missing:
                try:
                    df = compute_feature(feature, referenced, entities)
                except Exception as e:  # The recording is failed (its other features are not combined)
                    qc = {**entities, "error": repr(e)}
                    write_atomic(cache_qc, json.dumps(qc))
                    break
                save_atomic(df, files[feature])
    if "error" in qc or preprocess_only:
        return None, None, qc
    return *combine(files.values()), qc


def is_done(recording, cache_dir, features):
    """Whether a recording has all the features cached, or failed (and is not retried)."""
    prefix = recording_prefix(recording["name"])
    qc = cache_dir / f"{prefix}_qc.json"
    if retry(qc.exists) and "error" in json.loads(retry(qc.read_text)):
        return True
    return all(retry((cache_dir / f"{prefix}_{feature}.csv").exists) for feature in features)


def unique():
    """Part of the name of a temporary file that no other process writes: tasks on different nodes
    can have the same PID, so that one truncated the other's file (and a third read it empty)."""
    return f"{socket.gethostname()}.{os.getpid()}"


def write_atomic(path, text):
    """Write a file in one step, so that concurrent shards never read it half-written, and a
    task killed at its wall time never leaves a truncated file that the next run would take as
    complete (a leftover .tmp file is harmless)."""
    tmp = path.with_name(f"{path.name}.{unique()}.tmp")
    tmp.write_text(text)
    tmp.replace(path)


def save_atomic(df, path):
    """Save a DataFrame as CSV in one step (see write_atomic())."""
    tmp = path.with_name(f"{path.name}.{unique()}.tmp")
    df.to_csv(tmp, index=False)
    tmp.replace(path)


def read_json(path):
    """A JSON file (None if missing)."""
    return json.loads(path.read_text()) if path.exists() else None


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", default="ds005385", help="OpenNeuro dataset (streamed one recording at a time).")
    parser.add_argument("--bids", type=Path, default=None, help="Process a local copy of the dataset (BIDS root) instead.")
    parser.add_argument("--n-subjects", type=int, default=None, help="Only process the first N subjects (alphabetical order).")
    parser.add_argument("--session", nargs="+", default=None, help="Only process these sessions (e.g., 'ses-1', or 'ses-00 ses-02').")
    parser.add_argument("--out", type=Path, default=None, help="Output directory (default: data/features/<dataset>).")
    parser.add_argument(
        "--features",
        nargs="+",
        choices=list(FEATURE_FUNCTIONS),
        default=list(FEATURE_FUNCTIONS),
        help="Features to compute (default: all). Each is cached separately, so adding one only computes that one.",
    )
    parser.add_argument(
        "--shard",
        default=None,
        help="Only process shard I of N ('I/N', I from 0), e.g. in one task of an HPC array job. "
        "The results are cached but not combined: run again without --shard to combine them.",
    )
    parser.add_argument(
        "--epochs-cache",
        type=Path,
        default=None,
        help="Cache the clean epochs of each recording in this directory, and reuse them, so that all the functions of a "
        "recording use the same clean epochs whichever job computes them (e.g., function passes on the HPC).",
    )
    parser.add_argument(
        "--preprocess-only",
        action="store_true",
        help="Only preprocess the recordings that miss one of the --features, and cache their clean epochs (--epochs-cache).",
    )
    parser.add_argument("--n-jobs", type=int, default=4, help="Number of recordings processed in parallel.")
    parser.add_argument("--overwrite", action="store_true", help="Recompute all recordings (e.g., after changing a feature function).")
    args = parser.parse_args()
    if args.shard and args.overwrite:
        parser.error("--overwrite would delete the results of the other shards: use a new --out instead")
    if args.preprocess_only and not args.epochs_cache:
        parser.error("--preprocess-only needs --epochs-cache")

    name = args.bids.name if args.bids else args.dataset
    out = args.out or DATA / "features" / name
    cache_dir = out / "recordings"

    # Cached results are only valid for the parameters they were computed with (adding a
    # feature function does not invalidate the others). Written only when it changes, since the
    # tasks of an array job start together
    params = json.loads(json.dumps({**PARAMS, "bands": BANDS, **({"dataset": DATASETS[name]} if name in DATASETS else {})}))
    params_file = out / "params.json"
    cached = read_json(params_file)
    if args.overwrite:
        shutil.rmtree(cache_dir, ignore_errors=True)
    elif cache_dir.exists() and any(cache_dir.iterdir()) and cached != params:
        raise SystemExit(f"Parameters differ from those of the cached results in {cache_dir}. Use --overwrite to recompute.")
    cache_dir.mkdir(parents=True, exist_ok=True)
    if cached != params:
        write_atomic(params_file, json.dumps(params, indent=2))

    # The cached epochs are only valid for the preprocessing parameters they were computed with
    if args.epochs_cache:
        preprocessing = {key: params[key] for key in [*PREPROCESSING, "dataset"] if key in params}
        epochs_params = args.epochs_cache / "params.json"
        cached = read_json(epochs_params)
        if cached is not None and cached != preprocessing:
            raise SystemExit(f"Preprocessing parameters differ from those of the cached epochs in {args.epochs_cache}: use another --epochs-cache.")
        args.epochs_cache.mkdir(parents=True, exist_ok=True)
        if cached is None:
            write_atomic(epochs_params, json.dumps(preprocessing, indent=2))

    if args.bids:
        bids_root = args.bids
        recordings = find_local_recordings(bids_root, args.n_subjects, args.session)
    else:
        bids_root = download_metadata(args.dataset, DATA)  # Top-level files only (e.g., participants.tsv)
        recordings = find_remote_recordings(args.dataset, args.n_subjects, args.session)
    if args.shard:
        i, n = (int(x) for x in args.shard.split("/"))
        if not 0 <= i < n:
            parser.error(f"--shard {args.shard}: I must be between 0 and N - 1")
        recordings = recordings[i::n]  # Interleaved, so that shards get similar recordings
    n_done = sum(is_done(r, cache_dir, args.features) for r in recordings)
    source = args.bids or "OpenNeuro " + args.dataset
    print(f"{len(recordings)} recordings ({n_done} already processed), source: {source}, features: {', '.join(args.features)}", flush=True)
    start = time.time()
    results = Parallel(n_jobs=args.n_jobs, verbose=5)(
        delayed(process)(r, bids_root, cache_dir, args.features, args.epochs_cache, args.preprocess_only) for r in recordings
    )

    qc = pd.DataFrame([q for _, _, q in results])
    n_failed = qc["error"].notna().sum() if "error" in qc else 0
    summary = f"{len(recordings)} recordings, {n_failed} failed or excluded, {(time.time() - start) / 60:.1f} min"
    if args.shard or args.preprocess_only:
        print(f"REPORT {'preprocess' if args.preprocess_only else 'shard'} {args.shard or ''} | {summary}")
        return

    features = pd.concat([f for f, _, _ in results if f is not None], ignore_index=True)
    epochwise = [e for _, e, _ in results if e is not None]
    features.to_csv(out / "features.csv", index=False)
    if epochwise:
        pd.concat(epochwise, ignore_index=True).to_csv(out / "features_epochs.csv.gz", index=False)
    qc.to_csv(out / "qc.csv", index=False)
    print(f"REPORT combine | {summary} | {len(features)} rows ({features.shape[1]} columns) saved to {out}")


if __name__ == "__main__":
    main()
