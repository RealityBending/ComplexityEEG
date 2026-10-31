"""Preprocess resting-state EEG recordings (BIDS) and extract features.

Each recording is cleaned (cropping, band-pass filtering, resampling, bad channel
interpolation, average reference, ICA-based ocular artifact removal), cut into
fixed-length epochs, and epochs with excessive amplitude are dropped. The clean epochs
are then re-referenced to each reference of interest (e.g., average, linked mastoids),
and features are computed for each channel.

By default, the recordings are streamed from OpenNeuro: each one is downloaded to a
temporary folder, processed and deleted, so that the dataset is never stored locally.
Use --bids to process a local copy instead. The results of each recording are cached
(in <out>/recordings/), so that an interrupted run resumes where it stopped.

Outputs (in --out, by default data/features/<dataset>):
- features.csv: one row per recording x reference x channel, one column per feature
- qc.csv: one row per recording, with preprocessing information
- params.json: preprocessing parameters

Example (from the repository root):
    python analysis/make_features.py --dataset ds005385 --n-subjects 10 --session ses-1
"""

import argparse
import json
import re
import shutil
import tempfile
import warnings
from pathlib import Path

import mne
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from download_data import download, download_metadata, list_subject_files

PARAMS = {
    "crop_edges": 2.0,  # seconds removed at the start and end of each recording
    "max_duration": 180.0,  # seconds kept after cropping (same length for all recordings)
    "l_freq": 1.0,  # band-pass filter (Hz)
    "h_freq": 45.0,
    "sfreq": 250,  # resampling frequency (Hz)
    "montage": "standard_1005",
    "bad_channel_z": 5.0,  # robust z-score threshold on log channel amplitude
    "ica_n_components": 20,
    "veog_proxies": ["Fp1", "Fp2"],  # channels used to find blink ICs (no EOG channels)
    "heog_proxy": ["F8", "F7"],  # bipolar pair used to find horizontal eye movement ICs
    "eog_threshold": 0.5,  # absolute correlation between an IC and a proxy channel
    "epoch_duration": 2.0,  # seconds
    "reject_ptp": 150e-6,  # peak-to-peak amplitude threshold for epochs (V)
    "max_prop_rejected": 0.5,  # recordings with more rejected epochs are excluded from the features
    "references": {"average": "average", "mastoids": ["TP9", "TP10"]},  # TP9/TP10 as mastoid proxies
    "specparam": {  # spectral parameterization (FOOOF) settings
        "freq_range": [2, 40],  # avoids the edges of the band-pass filter
        "peak_width_limits": [1, 12],  # lower limit = 2x the frequency resolution (0.5 Hz)
        "max_n_peaks": 6,
        "min_peak_height": 0.05,  # log10 power above the aperiodic component
        "aperiodic_mode": "fixed",  # no knee
    },
    "alpha_peak_range": [7, 14],  # Hz, range in which the alpha peak is searched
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

    raw.filter(PARAMS["l_freq"], PARAMS["h_freq"], verbose=False)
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
    epochs.drop_bad(reject={"eeg": PARAMS["reject_ptp"]}, verbose=False)
    qc["prop_epochs_rejected"] = round(1 - len(epochs) / qc["n_epochs"], 3)
    return epochs, qc


def rereference(epochs, reference):
    """Re-reference the (average-referenced) clean epochs. Reference channels are dropped."""
    if reference == "average":
        return epochs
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
        out[f"Power_{band}"] = np.log10(absolute)
        out[f"RelPower_{band}"] = absolute / total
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
        "Aperiodic_Offset": fg.get_params("aperiodic_params", "offset"),
        "Aperiodic_Exponent": fg.get_params("aperiodic_params", "exponent"),
        "AlphaPeak_Frequency": alpha[:, 0],
        "AlphaPeak_Power": np.where(np.isnan(alpha[:, 1]) & ~np.isnan(r2), 0, alpha[:, 1]),
        "AlphaPeak_Bandwidth": alpha[:, 2],
        "QC_SpecParam_R2": r2,
        "QC_SpecParam_Error": fg.get_params("error"),
    }
    return pd.DataFrame(out, index=pd.Index(epochs.ch_names, name="channel"))


FEATURES = [band_power, spectral_parameters]


# =============================================================================
# Main
# =============================================================================
def extract(path, bids_root, entities):
    """Preprocess a recording and compute its features (for each reference)."""
    try:
        raw, reference = load_raw(path, bids_root, entities.get("task"))
        epochs, qc = preprocess(raw, reference)
        if qc["prop_epochs_rejected"] > PARAMS["max_prop_rejected"]:
            return None, {**entities, **qc, "error": "Too many rejected epochs"}

        # Same clean epochs for all references, so that only the reference differs
        features = []
        for name, ref in PARAMS["references"].items():
            if ref != "average" and not set(ref).issubset(epochs.ch_names):
                continue  # reference channels not available in this montage
            referenced = rereference(epochs, ref)
            out = pd.concat([feature(referenced) for feature in FEATURES], axis=1).reset_index()
            out.insert(0, "reference", name)
            features.append(out)
        features = pd.concat(features, ignore_index=True)
    except Exception as e:
        return None, {**entities, "error": repr(e)}
    for i, (name, value) in enumerate(entities.items()):
        features.insert(i, name, value)
    return features, {**entities, **qc}


def process(recording, bids_root, cache_dir):
    """Process one recording (downloading it first if remote), or load its cached results."""
    prefix = recording_prefix(recording["name"])
    cache_features, cache_qc = cache_dir / f"{prefix}_features.csv", cache_dir / f"{prefix}_qc.json"
    if not cache_qc.exists():
        entities = parse_entities(Path(recording["name"]))
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            path = recording.get("path")
            if path is None:  # Remote: download to a temporary folder (deleted after processing)
                try:
                    for key, size in recording["files"]:
                        download(key, size, tmp)
                except Exception as e:
                    return None, {**entities, "error": f"Download failed: {e!r}"}  # Not cached: retried next run
                path = Path(tmp) / recording["key"]
            features, qc = extract(path, bids_root, entities)
        if features is not None:
            features.to_csv(cache_features, index=False)
        cache_qc.write_text(json.dumps(qc))

    features = pd.read_csv(cache_features) if cache_features.exists() else None
    return features, json.loads(cache_qc.read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", default="ds005385", help="OpenNeuro dataset (streamed one recording at a time).")
    parser.add_argument("--bids", type=Path, default=None, help="Process a local copy of the dataset (BIDS root) instead.")
    parser.add_argument("--n-subjects", type=int, default=None, help="Only process the first N subjects (alphabetical order).")
    parser.add_argument("--session", default=None, help="Only process this session (e.g., 'ses-1').")
    parser.add_argument("--out", type=Path, default=None, help="Output directory (default: data/features/<dataset>).")
    parser.add_argument("--n-jobs", type=int, default=4, help="Number of recordings processed in parallel.")
    parser.add_argument("--overwrite", action="store_true", help="Recompute all recordings (e.g., after changing the features).")
    args = parser.parse_args()

    out = args.out or DATA / "features" / (args.bids.name if args.bids else args.dataset)
    cache_dir = out / "recordings"

    # Cached results are only valid for the parameters they were computed with
    params = json.loads(json.dumps({**PARAMS, "bands": BANDS, "features": [f.__name__ for f in FEATURES]}))
    params_file = out / "params.json"
    if args.overwrite:
        shutil.rmtree(cache_dir, ignore_errors=True)
    elif cache_dir.exists() and any(cache_dir.iterdir()) and (not params_file.exists() or json.loads(params_file.read_text()) != params):
        raise SystemExit(f"Parameters differ from those of the cached results in {cache_dir}. Use --overwrite to recompute.")
    cache_dir.mkdir(parents=True, exist_ok=True)
    params_file.write_text(json.dumps(params, indent=2))

    if args.bids:
        bids_root = args.bids
        recordings = find_local_recordings(bids_root, args.n_subjects, args.session)
    else:
        bids_root = download_metadata(args.dataset, DATA)  # Top-level files only (e.g., participants.tsv)
        recordings = find_remote_recordings(args.dataset, args.n_subjects, args.session)
    n_cached = sum((cache_dir / f"{recording_prefix(r['name'])}_qc.json").exists() for r in recordings)
    print(f"{len(recordings)} recordings ({n_cached} already processed), source: {args.bids or 'OpenNeuro ' + args.dataset}")
    results = Parallel(n_jobs=args.n_jobs, verbose=5)(delayed(process)(r, bids_root, cache_dir) for r in recordings)

    features = pd.concat([f for f, _ in results if f is not None], ignore_index=True)
    qc = pd.DataFrame([q for _, q in results])
    features.to_csv(out / "features.csv", index=False)
    qc.to_csv(out / "qc.csv", index=False)

    n_failed = qc["error"].notna().sum() if "error" in qc else 0
    print(f"Saved {len(features)} rows ({features.shape[1]} columns) to {out} ({n_failed} recordings failed or excluded)")


if __name__ == "__main__":
    main()
