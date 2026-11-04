"""Preprocess resting-state EEG recordings (BIDS) and extract features.

Each recording is cleaned (cropping, band-pass filtering, resampling, bad channel
interpolation, average reference, ICA-based ocular artifact removal), cut into
fixed-length epochs, and epochs with excessive amplitude are dropped. The clean epochs
are then re-referenced to each reference of interest (e.g., average, linked mastoids,
current source density), and features are computed for each channel.

By default, the recordings are streamed from OpenNeuro: each one is downloaded to a
temporary folder, processed and deleted, so that the dataset is never stored locally.
Use --bids to process a local copy instead. The results of each recording are cached
(in <out>/recordings/, one file per feature), so that an interrupted run resumes where it
stopped and a new feature is computed alone. On the HPC, --shard splits the recordings
across the tasks of an array job (see analysis/server/).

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
import os
import re
import shutil
import tempfile
import time
import warnings
from pathlib import Path

import mne
import neurokit2 as nk
import numpy as np
import pandas as pd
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
}

BANDS = {"Delta": (1, 4), "Theta": (4, 8), "Alpha": (8, 13), "Beta": (13, 30), "Gamma": (30, 45)}
BIDS_ENTITIES = {"sub": "participant_id", "ses": "session", "task": "task", "acq": "acquisition", "run": "run"}
BIDS_CHANNEL_TYPES = {"EEG": "eeg", "EOG": "eog", "VEOG": "eog", "HEOG": "eog", "ECG": "ecg", "EMG": "emg", "TRIG": "stim"}
EEG_EXTENSIONS = [".edf", ".bdf", ".vhdr", ".set", ".fif"]
DATA = Path(__file__).resolve().parents[1] / "data"


# =============================================================================
# Loading
# =============================================================================
def is_recording(name):
    return "_eeg." in name and Path(name).suffix in EEG_EXTENSIONS


def recording_prefix(name):
    return name[: name.rindex("_eeg")]


def find_local_recordings(bids_root, n_subjects=None, session=None):
    """Find the recordings of a local BIDS dataset."""
    files = sorted(f for f in Path(bids_root).glob("sub-*/**/eeg/*") if is_recording(f.name))
    subjects = sorted({f.relative_to(bids_root).parts[0] for f in files})[:n_subjects]
    files = [f for f in files if f.relative_to(bids_root).parts[0] in subjects and (session is None or session in f.parts)]
    return [{"name": f.name, "path": f} for f in files]


def find_remote_recordings(dataset, n_subjects=None, session=None):
    """Find the recordings of an OpenNeuro dataset, with the files needed to process each one."""
    keys, _ = list_subject_files(dataset, n_subjects, session)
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


def load_raw(path, bids_root, task):
    """Load a recording, keep EEG channels, and add back the reference channel if needed."""
    prefix = path.name[: path.name.rindex("_eeg")]

    # Metadata (with BIDS inheritance from a top-level task sidecar)
    meta = {}
    for f in [Path(bids_root) / f"task-{task}_eeg.json", path.with_name(f"{prefix}_eeg.json")]:
        if f.exists():
            meta.update(json.loads(f.read_text(encoding="utf-8")))

    raw = mne.io.read_raw(path, preload=True, verbose=False)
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

    # Add back the online reference channel (flat) so that it is recovered by re-referencing
    reference = positions.get(str(meta.get("EEGReference", "")).strip().lower())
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
    settings = PARAMS["embedding"]
    by_length = PARAMS["by_length"]
    epochs = epochs.copy().pick([ch for ch in by_length["channels"] if ch in epochs.ch_names])
    r_range = np.array(PARAMS["complexity"]["tolerance_values"])
    data = epochs.get_data()  # (n_epochs, n_channels, n_times)
    delay_name = f"Delay_{settings['delay_method'].capitalize()}"
    out = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # including the median of windows without an estimate
        for length in by_length["lengths"]:
            starts, n = window_starts(epochs, length)
            delays = np.full((len(starts), data.shape[1]), np.nan)
            dimensions = delays.copy()
            curves = np.full((*delays.shape, settings["dimension_max"]), np.nan)
            tolerances = {m: delays.copy() for m in by_length["dimensions"]}
            apen = {m: np.full((*delays.shape, len(r_range)), np.nan) for m in by_length["dimensions"]}
            for i, start in enumerate(starts):
                for j, signal in enumerate(window(data, start, n)):
                    delays[i, j], _ = estimate(
                        nk.complexity_delay, signal, delay_max=settings["delay_max"], method=settings["delay_method"], silent=True
                    )
                    dimensions[i, j], info = estimate(
                        nk.complexity_dimension,
                        signal,
                        delay=settings["dimension_delay"],
                        dimension_max=settings["dimension_max"],
                        method="fnn",
                    )
                    curves[i, j] = info.get("f3", np.nan)
                    scores = apen_curves(signal, settings["dimension_delay"], by_length["dimensions"], r_range)
                    for m in by_length["dimensions"]:
                        tolerances[m][i, j] = apen_maximum(r_range, scores[m])
                        apen[m][i, j] = scores[m]
            out[f"{delay_name}_{length}s"] = np.nanmedian(delays, axis=0)
            out[f"Dimension_FNN_{length}s"] = np.nanmedian(dimensions, axis=0)
            out[f"QC_Windows_{length}s"] = len(starts)
            out.update({f"QC_FNN_{length}s_m{m}": v for m, v in enumerate(np.nanmedian(curves, axis=0).T, start=1)})
            for m in by_length["dimensions"]:
                out[f"Tolerance_MaxApEn_m{m}_{length}s"] = np.nanmedian(tolerances[m], axis=0)
                out[f"QC_ApEnMax_m{m}_{length}s"] = np.nanmedian(np.nanmax(apen[m], axis=2), axis=0)
                curve = np.nanmedian(apen[m], axis=0).round(4)  # (channels, tolerances)
                out.update({f"QC_ApEn_m{m}_{length}s_r{round(r * 100)}": v for r, v in zip(r_range, curve.T)})
    return pd.DataFrame(out, index=pd.Index(epochs.ch_names, name="channel"))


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


def multiscale_entropy(signal, rescaled=False):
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
    (Nikulin & Brismar, 2004; Kosciessa et al., 2020)."""
    settings = PARAMS["complexity"]
    m, r = settings["mse_dimension"], settings["mse_tolerance"]
    if not rescaled:
        mse, info = nk.entropy_multiscale(signal, scale=settings["mse_scales"], dimension=m, tolerance=r)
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
    settings, by_length = PARAMS["complexity"], PARAMS["by_length"]
    epochs = epochs.copy().pick([ch for ch in by_length["channels"] if ch in epochs.ch_names])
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
    # default tolerance), so that both distances have the same density of recurrences: the Euclidean (the default),
    # and the Chebyshev distance of sample, approximate and Kolmogorov entropy, with which a recurrence at m + 1 is
    # a recurrence at m that recurs again one delay later along its diagonal (a match of sample entropy)
    embedded_outputs = {
        "RQAE": lambda x, m: nk.complexity_rqa(x, delay=delay, dimension=m, distance="euclidean")[0].iloc[0],
        "RQAC": lambda x, m: nk.complexity_rqa(x, delay=delay, dimension=m, distance="chebyshev")[0].iloc[0],
    }
    other_outputs = {
        "MFDFA": lambda x: nk.fractal_dfa(x, scale=dfa_scales, multifractal=True)[0].iloc[0],  # the scales of DFA
    }
    outputs = {"RQAE": RQA_OUTPUTS, "RQAC": RQA_OUTPUTS, "MFDFA": MFDFA_OUTPUTS}
    data = epochs.get_data()  # (n_epochs, n_channels, n_times)
    rows = {}  # (channel, first epoch): values of the windows of all lengths starting there
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for k, length in enumerate(by_length["lengths"]):
            starts, n = window_starts(epochs, length)
            for start in starts:
                for channel, x in zip(epochs.ch_names, window(data, start, n)):
                    row = rows.setdefault((channel, window_epoch(epochs, start)), {})
                    row.update({f"Length_{name}_{length}s": index_value(f, x) for name, f in others.items()})
                    for name, f in other_outputs.items():
                        row.update({f"Length_{name}_{o}_{length}s": v for o, v in index_values(f, outputs[name], x).items()})
                    for m in by_length["index_dimensions"]:
                        r = by_length["tolerances"][m][k]
                        row.update({f"Length_{name}_m{m}_{length}s": index_value(f, x, m, r) for name, f in tolerant.items()})
                        row.update({f"Length_{name}_m{m}_{length}s": index_value(f, x, m) for name, f in embedded.items()})
                        for name, f in embedded_outputs.items():
                            values = index_values(f, outputs[name], x, m)
                            row.update({f"Length_{name}_{o}_m{m}_{length}s": v for o, v in values.items()})
    return pd.DataFrame([{"channel": c, "epoch": e, **v} for (c, e), v in rows.items()]).set_index(["channel", "epoch"])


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


FEATURES = [band_power, spectral_parameters, signal_quality, delay_curve, embedding_features, embedding_by_length]
EPOCH_FEATURES = [complexity_by_length]


# =============================================================================
# Main
# =============================================================================
FEATURE_FUNCTIONS = {f.__name__: f for f in FEATURES + EPOCH_FEATURES}
IDENTIFIERS = [*BIDS_ENTITIES.values(), "reference", "channel", "epoch"]


def extract(path, bids_root, entities, features):
    """Preprocess a recording and compute the given features for each reference.

    Returns one DataFrame per feature, with one row per reference and channel (and epoch, for
    the epoch-level features), and the preprocessing information.
    """
    try:
        raw, reference = load_raw(path, bids_root, entities.get("task"))
        epochs, qc = preprocess(raw, reference)
        if qc["prop_epochs_rejected"] > PARAMS["max_prop_rejected"]:
            return {}, {**entities, **qc, "error": "Too many rejected epochs"}

        # Same clean epochs for all references, so that only the reference differs
        out = {feature: [] for feature in features}
        for name, ref in PARAMS["references"].items():
            if isinstance(ref, list) and not set(ref).issubset(epochs.ch_names):
                continue  # reference channels not available in this montage
            referenced = rereference(epochs, ref)
            for feature in features:
                df = FEATURE_FUNCTIONS[feature](referenced).reset_index()
                df.insert(0, "reference", name)
                out[feature].append(df)
        out = {feature: pd.concat(dfs, ignore_index=True) for feature, dfs in out.items()}
    except Exception as e:
        return {}, {**entities, "error": repr(e)}
    for df in out.values():
        for i, (name, value) in enumerate(entities.items()):
            df.insert(i, name, value)
    return out, {**entities, **qc}


def combine(files):
    """Merge the cached features of a recording, per channel and per epoch.

    The channel-level features include the median of the epoch-level features across epochs.
    """
    channel, epochwise = [], []
    for file in files:
        df = pd.read_csv(file)
        keys = [c for c in df.columns if c in IDENTIFIERS]
        df = df.set_index(keys)
        if "epoch" in keys:
            epochwise.append(df)
            channel.append(df.groupby(level=[k for k in keys if k != "epoch"], sort=False).median())
        else:
            channel.append(df)
    channel = pd.concat(channel, axis=1).copy().reset_index()  # copy() defragments (PerformanceWarning)
    return channel, pd.concat(epochwise, axis=1).reset_index() if epochwise else None


def process(recording, bids_root, cache_dir, features):
    """Process one recording (downloading it first if remote), or load its cached results.

    Each feature is cached in its own file, so that adding a feature only computes that one
    (the recording is preprocessed again, which takes seconds). Failed or excluded recordings
    are cached too (their qc.json has an error) and not retried, except failed downloads.
    The cache files are written atomically, so that a task killed at its wall time leaves no
    truncated file behind: rerunning the same command only redoes what was in flight.
    """
    prefix = recording_prefix(recording["name"])
    cache_qc = cache_dir / f"{prefix}_qc.json"
    files = {feature: cache_dir / f"{prefix}_{feature}.csv" for feature in features}
    qc = json.loads(cache_qc.read_text()) if cache_qc.exists() else {}
    missing = [feature for feature, file in files.items() if not file.exists()]
    if missing and "error" not in qc:
        entities = parse_entities(Path(recording["name"]))
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            path = recording.get("path")
            if path is None:  # Remote: download to a temporary folder (deleted after processing)
                try:
                    for key, size in recording["files"]:
                        download(key, size, tmp)
                except Exception as e:
                    return None, None, {**entities, "error": f"Download failed: {e!r}"}  # Not cached: retried next run
                path = Path(tmp) / recording["key"]
            computed, qc = extract(path, bids_root, entities, missing)
        for feature, df in computed.items():
            save_atomic(df, files[feature])
        write_atomic(cache_qc, json.dumps(qc))
    if "error" in qc:
        return None, None, qc
    return *combine(files.values()), qc


def is_done(recording, cache_dir, features):
    """Whether a recording has all the features cached, or failed (and is not retried)."""
    prefix = recording_prefix(recording["name"])
    qc = cache_dir / f"{prefix}_qc.json"
    if qc.exists() and "error" in json.loads(qc.read_text()):
        return True
    return all((cache_dir / f"{prefix}_{feature}.csv").exists() for feature in features)


def write_atomic(path, text):
    """Write a file in one step, so that concurrent shards never read it half-written, and a
    task killed at its wall time never leaves a truncated file that the next run would take as
    complete (a leftover .tmp file is harmless)."""
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(text)
    tmp.replace(path)


def save_atomic(df, path):
    """Save a DataFrame as CSV in one step (see write_atomic())."""
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    df.to_csv(tmp, index=False)
    tmp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", default="ds005385", help="OpenNeuro dataset (streamed one recording at a time).")
    parser.add_argument("--bids", type=Path, default=None, help="Process a local copy of the dataset (BIDS root) instead.")
    parser.add_argument("--n-subjects", type=int, default=None, help="Only process the first N subjects (alphabetical order).")
    parser.add_argument("--session", default=None, help="Only process this session (e.g., 'ses-1').")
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
    parser.add_argument("--n-jobs", type=int, default=4, help="Number of recordings processed in parallel.")
    parser.add_argument("--overwrite", action="store_true", help="Recompute all recordings (e.g., after changing a feature function).")
    args = parser.parse_args()
    if args.shard and args.overwrite:
        parser.error("--overwrite would delete the results of the other shards: use a new --out instead")

    out = args.out or DATA / "features" / (args.bids.name if args.bids else args.dataset)
    cache_dir = out / "recordings"

    # Cached results are only valid for the parameters they were computed with (adding a
    # feature function does not invalidate the others)
    params = json.loads(json.dumps({**PARAMS, "bands": BANDS}))
    params_file = out / "params.json"
    if args.overwrite:
        shutil.rmtree(cache_dir, ignore_errors=True)
    elif cache_dir.exists() and any(cache_dir.iterdir()) and (not params_file.exists() or json.loads(params_file.read_text()) != params):
        raise SystemExit(f"Parameters differ from those of the cached results in {cache_dir}. Use --overwrite to recompute.")
    cache_dir.mkdir(parents=True, exist_ok=True)
    write_atomic(params_file, json.dumps(params, indent=2))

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
    results = Parallel(n_jobs=args.n_jobs, verbose=5)(delayed(process)(r, bids_root, cache_dir, args.features) for r in recordings)

    qc = pd.DataFrame([q for _, _, q in results])
    n_failed = qc["error"].notna().sum() if "error" in qc else 0
    summary = f"{len(recordings)} recordings, {n_failed} failed or excluded, {(time.time() - start) / 60:.1f} min"
    if args.shard:
        print(f"REPORT shard {args.shard} | {summary}")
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
