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
        "segment_length": 8,  # s, non-overlapping segments of consecutive clean epochs (chosen from complexity_by_length())
        "dimension": 5,  # floor of the FNN curve in >= 6-s windows
        "tolerance": 0.66,  # x SD (sample and approximate entropy): the optimum for the segment length and dimension (see by_length)
        "tolerance_range": [0.02, 1.2, 0.02],  # x SD: start, stop and step of the values tried (maximum of approximate entropy)
        "tolerance_n_segments": 3,  # evenly spaced segments in which the tolerance is estimated (slow; embedding_features())
        "cd_radius": 16,  # number of radii (correlation dimension): same values as the default (64) at half the cost
        "higuchi_kmax": 10,  # fixed (NeuroKit2's default optimizes it for each signal)
        "dfa_scales": [10, 50],  # samples, range of the 8 log-spaced scales: fixed, as the default range grows with length
    },
    "by_length": {  # how the parameters (embedding_by_length()) and the indices (complexity_by_length()) depend on length
        "lengths": [2, 4, 6, 8, 10],  # s, of consecutive clean epochs: the same for both, as the parameters must match the length
        "n_windows": 3,  # evenly spaced windows per length for the parameters (the indices use all segments)
        "channels": ["Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8", "T7", "C3", "Cz", "C4", "T8", "P7", "P3", "Pz", "P4", "P8", "O1", "O2"],  # 10-20 system (slow)
        "dimensions": [4, 5],  # compared: floor of the FNN curve in 2-s and in >= 6-s windows
        # x SD, for each dimension and length: the median optimal tolerance of the pilot (maximum of approximate entropy,
        # embedding_by_length()), since it depends on both. The usual 0.2 SD is also kept, for comparison (LengthR02_)
        "tolerances": {4: [0.66, 0.58, 0.54, 0.50, 0.48], 5: [0.84, 0.74, 0.70, 0.66, 0.64]},
        "usual_tolerance": 0.2,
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


# The complexity indices and their parameters are computed in segments of consecutive clean
# epochs (so that none spans a rejected epoch), each standardized.
def segment_starts(epochs, length):
    """First epoch of the non-overlapping segments of `length` seconds that cover the
    recording, and the number of epochs per segment."""
    n = round(length / PARAMS["epoch_duration"])
    runs = np.split(np.arange(len(epochs)), np.where(np.diff(epochs.selection) != 1)[0] + 1)
    return [run[i] for run in runs for i in range(0, len(run) - n + 1, n)], n


def segment(data, start, n):
    """Signals of the segment of n epochs starting at `start` (epochs end to end), standardized."""
    signals = data[start : start + n].transpose(1, 0, 2).reshape(data.shape[1], -1)
    return (signals - signals.mean(axis=1, keepdims=True)) / signals.std(axis=1, ddof=1, keepdims=True)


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
    local minimum, see embedding_features()), in the segments of the complexity indices,
    averaged across segments like a Welch spectrum. It shows whether the minimum is well
    defined, which the delay alone cannot. It is a separate function so that it is cached on
    its own (embedding_features() is slow): about 1 min of CPU per reference.
    """
    settings = PARAMS["embedding"]
    data = epochs.get_data()  # (n_epochs, n_channels, n_times)
    starts, n = segment_starts(epochs, PARAMS["complexity"]["segment_length"])
    curves = np.full((len(starts), data.shape[1], settings["delay_max"]), np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # including the mean of channels without a curve
        for i, start in enumerate(starts):
            for j, signal in enumerate(segment(data, start, n)):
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


def embedding_by_length(epochs):
    """Optimal delay, dimension and tolerance of the embedding in windows of increasing length.

    The estimates depend on the length of the signal: the dimension and the tolerance because,
    with more points, neighbours are closer and finer (noisier) structure is resolved, and the
    delay at least through its noise. The lengths are those of complexity_by_length(), since the
    parameters of an index must match the length it is computed on, and the windows come from
    the same grid as its segments (consecutive clean epochs, so that none spans a rejected
    epoch). Up to n_windows evenly spaced windows of each length are used, fewer when there are
    not enough consecutive clean epochs (QC_Windows_<length>s), and each is standardized. For
    each length, the median across windows of: the optimal delay (in samples), the FNN
    dimension (with the fixed delay, as for the complexity indices) and its curve
    (QC_FNN_<length>s_m<m>), and, for each dimension compared, the tolerance at which
    approximate entropy is maximal (Tolerance_MaxApEn_m<m>_<length>s), that maximum
    (QC_ApEnMax_m<m>_<length>s) and the curve (QC_ApEn_m<m>_<length>s_r<100 r>, rounded to
    limit the size of features.csv). This is slow, so only the channels of the 10-20 system are
    used (about 17 min of CPU per reference, mostly for the tolerance).
    """
    settings = PARAMS["embedding"]
    by_length = PARAMS["by_length"]
    epochs = epochs.copy().pick([ch for ch in by_length["channels"] if ch in epochs.ch_names])
    first, last, step = PARAMS["complexity"]["tolerance_range"]
    r_range = np.round(np.arange(first, last + step / 2, step), 2)
    data = epochs.get_data()  # (n_epochs, n_channels, n_times)
    delay_name = f"Delay_{settings['delay_method'].capitalize()}"
    out = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # including the median of windows without an estimate
        for length in by_length["lengths"]:
            starts, n = segment_starts(epochs, length)
            starts = [starts[i] for i in np.linspace(0, len(starts) - 1, min(by_length["n_windows"], len(starts))).round().astype(int)]
            delays = np.full((len(starts), data.shape[1]), np.nan)
            dimensions = delays.copy()
            curves = np.full((*delays.shape, settings["dimension_max"]), np.nan)
            tolerances = {m: delays.copy() for m in by_length["dimensions"]}
            apen = {m: np.full((*delays.shape, len(r_range)), np.nan) for m in by_length["dimensions"]}
            for i, start in enumerate(starts):
                for j, signal in enumerate(segment(data, start, n)):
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
                    for m in by_length["dimensions"]:
                        r, info = estimate(
                            nk.complexity_tolerance, signal, method="maxApEn", r_range=r_range, delay=settings["dimension_delay"], dimension=m
                        )
                        if "Scores" in info:
                            tolerances[m][i, j] = r
                            apen[m][i, j] = info["Scores"]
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


# Epoch-level feature functions instead return a DataFrame indexed by channel and epoch (its
# index in the recording, counting rejected epochs). Their median across epochs is added to
# the channel-level features.
def complexity_by_length(epochs):
    """Complexity indices in segments of increasing length, to choose the segment length.

    The segments are made of consecutive clean epochs, so that none spans a rejected epoch, and
    cover the recording without overlapping: the total amount of data is about the same for all
    lengths, and only the length of the segments differs. Each segment is standardized (the
    correlation dimension fails on signals in volts), and the indices use the fixed delay and
    each dimension in PARAMS["by_length"]["dimensions"]. Sample and approximate entropy use the
    optimal tolerance of each dimension and length (by_length["tolerances"]), and, for
    comparison, the usual 0.2 SD (LengthR02_ columns, kept out of the Length_ ones).
    Epoch-level function: each row is a segment, indexed by its first epoch, so that the values
    of each segment are in features_epochs.csv.gz and their median across segments in
    features.csv. Columns are Length_<index>_<length>s, or Length_<index>_m<dimension>_<length>s.
    This is slow, so only the channels of the 10-20 system are used (about 9 min of CPU per
    reference, more than half for the correlation dimension, whose cost grows with the square
    of the segment length).
    """
    settings, by_length = PARAMS["complexity"], PARAMS["by_length"]
    epochs = epochs.copy().pick([ch for ch in by_length["channels"] if ch in epochs.ch_names])
    delay = PARAMS["embedding"]["dimension_delay"]
    dfa_scales = np.unique(np.geomspace(*settings["dfa_scales"], 8).astype(int))
    tolerant = {  # Indices that also take a tolerance (in SD, as the segments have an SD of 1): function(signal, dimension, r)
        "SampEn": lambda x, m, r: nk.entropy_sample(x, delay=delay, dimension=m, tolerance=r)[0],
        "ApEn": lambda x, m, r: nk.entropy_approximate(x, delay=delay, dimension=m, tolerance=r)[0],
    }
    embedded = {  # Other indices of the embedded signal: function(signal, dimension)
        "PermEn": lambda x, m: nk.entropy_permutation(x, delay=delay, dimension=m)[0],
        "SVDEn": lambda x, m: nk.entropy_svd(x, delay=delay, dimension=m)[0],
        "FI": lambda x, m: nk.fisher_information(x, delay=delay, dimension=m)[0],
        "CD": lambda x, m: nk.fractal_correlation(x, delay=delay, dimension=m, radius=settings["cd_radius"])[0],
    }
    others = {
        "HFD": lambda x: nk.fractal_higuchi(x, k_max=settings["higuchi_kmax"])[0],
        "KFD": lambda x: nk.fractal_katz(x)[0],
        "PFD": lambda x: nk.fractal_petrosian(x)[0],
        "DFA": lambda x: nk.fractal_dfa(x, scale=dfa_scales)[0],
        "LZC": lambda x: nk.complexity_lempelziv(x)[0],
        "Hjorth": lambda x: nk.complexity_hjorth(x)[0],
    }
    data = epochs.get_data()  # (n_epochs, n_channels, n_times)
    rows = {}  # (channel, first epoch): values of the segments of all lengths starting there
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for k, length in enumerate(by_length["lengths"]):
            starts, n = segment_starts(epochs, length)
            for start in starts:
                for channel, x in zip(epochs.ch_names, segment(data, start, n)):
                    row = rows.setdefault((channel, epochs.selection[start]), {})
                    row.update({f"Length_{name}_{length}s": index_value(f, x) for name, f in others.items()})
                    for m in by_length["dimensions"]:
                        r = by_length["tolerances"][m][k]
                        row.update({f"Length_{name}_m{m}_{length}s": index_value(f, x, m, r) for name, f in tolerant.items()})
                        row.update({f"Length_{name}_m{m}_{length}s": index_value(f, x, m) for name, f in embedded.items()})
                        r = by_length["usual_tolerance"]
                        row.update({f"LengthR02_{name}_m{m}_{length}s": index_value(f, x, m, r) for name, f in tolerant.items()})
    return pd.DataFrame([{"channel": c, "epoch": e, **v} for (c, e), v in rows.items()]).set_index(["channel", "epoch"])


def embedding_features(epochs):
    """Features derived from the embedding parameters, in the segments of the complexity indices.

    The delay, dimension and tolerance are fixed for the population, but how each signal relates
    to them may itself be a feature. In each segment of PARAMS["complexity"]["segment_length"]
    (consecutive clean epochs, standardized, as for the complexity indices), with the fixed delay
    and dimension:

    - Embedding_Delay: the optimal delay (in samples): the first local minimum of the mutual
      information between the signal and its delayed version (Fraser & Swinney, 1986).
    - Embedding_FNN_Slope: the steepest slope of the false-neighbour curve up to the fixed
      dimension (log10 proportion per dimension), i.e., how sharply the embedding unfolds.
    - Embedding_FNN_Floor: the proportion of false neighbours left at the fixed dimension.
    - Embedding_Tolerance and Embedding_ApEnMax: the tolerance (in SD) at which approximate
      entropy is maximal, and that maximum (Lu et al., 2008). This is slow, so only in up to
      tolerance_n_segments evenly spaced segments, whose median curve is saved for the choice
      of the tolerance (QC_ApEn_r<100 r>).

    Values are medians across segments (QC_Segments). About 10 min of CPU per reference (64
    channels), mostly for the tolerance.
    """
    settings = PARAMS["complexity"]
    delay, m = PARAMS["embedding"]["dimension_delay"], settings["dimension"]
    start, stop, step = settings["tolerance_range"]
    r_range = np.round(np.arange(start, stop + step / 2, step), 2)
    data = epochs.get_data()  # (n_epochs, n_channels, n_times)
    starts, n = segment_starts(epochs, settings["segment_length"])
    for_tolerance = set(np.linspace(0, len(starts) - 1, min(settings["tolerance_n_segments"], len(starts))).round().astype(int))
    names = ["Embedding_Delay", "Embedding_FNN_Slope", "Embedding_FNN_Floor", "Embedding_Tolerance", "Embedding_ApEnMax"]
    values = {name: np.full((len(starts), data.shape[1]), np.nan) for name in names}
    curves = np.full((len(starts), data.shape[1], len(r_range)), np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # including log10(0) and the median of segments without an estimate
        for i, s in enumerate(starts):
            for j, x in enumerate(segment(data, s, n)):
                values["Embedding_Delay"][i, j], _ = estimate(
                    nk.complexity_delay, x, delay_max=PARAMS["embedding"]["delay_max"], method=PARAMS["embedding"]["delay_method"], silent=True
                )
                _, info = estimate(nk.complexity_dimension, x, delay=delay, dimension_max=m, method="fnn")  # Curve up to m only
                fnn = info.get("f3", np.full(m, np.nan))
                slope = np.diff(np.log10(fnn)).min()
                values["Embedding_FNN_Slope"][i, j] = slope if np.isfinite(slope) else np.nan
                values["Embedding_FNN_Floor"][i, j] = fnn[m - 1]
                if i in for_tolerance:
                    r, info = estimate(nk.complexity_tolerance, x, method="maxApEn", r_range=r_range, delay=delay, dimension=m)
                    if "Scores" in info:
                        values["Embedding_Tolerance"][i, j] = r
                        values["Embedding_ApEnMax"][i, j] = np.max(info["Scores"])
                        curves[i, j] = info["Scores"]
        out = pd.DataFrame({name: np.nanmedian(v, axis=0) for name, v in values.items()}, index=pd.Index(epochs.ch_names, name="channel"))
        curve = pd.DataFrame(np.nanmedian(curves, axis=0), index=out.index, columns=[f"QC_ApEn_r{round(r * 100)}" for r in r_range])
    out["QC_Segments"] = len(starts)
    return pd.concat([out, curve], axis=1)


FEATURES = [band_power, spectral_parameters, signal_quality, delay_curve, embedding_by_length, embedding_features]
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
            df.to_csv(files[feature], index=False)
        cache_qc.write_text(json.dumps(qc))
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
    """Write a file in one step, so that concurrent shards never read it half-written."""
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(text)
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
