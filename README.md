# ComplexityEEG

## Aim

Many indices have been proposed to quantify the "complexity" of physiological signals: **entropy** measures (e.g., approximate, sample, permutation, multiscale, spectral entropy), **fractal dimensions** (e.g., Higuchi, Katz, Petrosian, DFA), and **information** measures (e.g., Fisher information, Lempel-Ziv complexity). These indices are often used interchangeably, but it is unclear how much they overlap and which distinct properties of the signal they capture.

This project studies the **structure of complexity indices computed on human resting-state EEG**. We will use **Exploratory Graph Analysis (EGA)** to estimate how many dimensions underlie these indices, which indices cluster together, and how robust this structure is (e.g., across datasets, recording conditions, scalp locations and EEG references).

This study is a follow-up of [*The Structure of Chaos*](https://github.com/DominiqueMakowski/ComplexityStructure) ([Makowski et al., 2022](https://www.mdpi.com/1099-4300/24/8/1036)). That study compared 112 complexity indices computed with NeuroKit2 on generated signals varying in noise, length and frequency spectrum, and proposed a parsimonious subset of 12 indices. Here, we examine the structure of complexity indices in real human EEG signals.

## Roadmap

1. **Identify suitable open-access datasets** *(in progress, see below)*
2. Preprocess the resting-state recordings and compute the complexity indices
3. Estimate the structure of the indices with EGA and assess its stability

## Pipeline

A pilot of the pipeline currently runs on 10 participants of the Dortmund Vital Study (session 1). The scripts are in [analysis/](analysis/). Commands are run from the repository root. The Python dependencies are `mne`, `scikit-learn`, `pandas`, `joblib` and `fooof` (1.1.1). The R dependencies are `tidyverse` and `easystats`.

```bash
# 1. Preprocess the recordings and extract features (streamed from OpenNeuro)
python analysis/make_features.py --dataset ds005385 --n-subjects 10 --session ses-1

# 2. Analyse the features
quarto render analysis/analysis.qmd
```

By default, [make_features.py](analysis/make_features.py) streams the recordings from OpenNeuro. Each recording is downloaded to a temporary folder, processed and deleted, so the dataset is never stored locally (with 4 parallel jobs, about 100 MB of disk is used at any time). The results of each recording are cached in `data/features/<dataset>/recordings/`, so an interrupted run resumes where it stopped. Changes to the preprocessing parameters are detected; use `--overwrite` to recompute everything, e.g., after changing a feature function. To work from a local copy instead, download it with [download_data.py](analysis/download_data.py) and pass `--bids data/ds005385`.

Each recording is processed as follows:

- Crop to 180 s (dropping the first and last 2 s)
- Add back the online reference channel (e.g., FCz)
- Band-pass filter (1–45 Hz) and resample to 250 Hz
- Interpolate bad channels (robust amplitude z-score > 5, after a temporary median reference)
- Re-reference to the average
- Remove ocular ICs. There are no EOG channels, so these are components correlating > 0.5 with Fp1/Fp2 (blinks) or with F8 − F7 (horizontal eye movements)
- Cut into 2-s epochs and drop epochs exceeding 150 µV peak-to-peak
- Exclude recordings with more than 50% of epochs rejected (flagged in `qc.csv`)
- Re-reference the clean epochs to each reference of interest: average, and linked mastoids (TP9/TP10 as proxies, dropped from the output). Both references use the same epochs, so only the reference differs.

Features are then computed for each channel and reference. For now, these are spectral features computed from the power spectrum (Welch, 2-s windows):

- **Band power:** absolute (log10 µV²) and relative power in the delta, theta, alpha, beta and gamma bands.
- **Spectral parameters:** spectral parameterization ([FOOOF](https://github.com/fooof-tools/fooof)) models the spectrum (2–40 Hz) as an aperiodic (1/f) component plus peaks. The features are the aperiodic offset and exponent, and the frequency, power and bandwidth of the largest alpha peak (7–14 Hz). The fit quality (R², error) is saved in columns prefixed with `QC_`.

New features (e.g., complexity indices) can be added as functions in the `FEATURES` list.

The script writes three files:

- `features.csv`: one row per recording × reference × channel, one column per feature
- `qc.csv`: one row per recording, with preprocessing information (bad channels, removed ICs, rejected epochs)
- `params.json`: the preprocessing parameters

[analysis.qmd](analysis/analysis.qmd) first plots the preprocessing quality of each recording, including the proportion of channels with a poor spectral fit (R² < 0.8). The spectral parameters of those channels are treated as missing. It then averages the features across channels, giving one row per participant, condition and reference (`pre` recordings only). It then shows the correlation matrix of the features for each condition and reference, and how similar the two references' matrices are.

## Datasets

### Selection criteria

- Open access (no or minimal data-use agreement)
- High channel density (≥ 64 channels)
- Long resting-state recordings (> 5 min per participant)
- Large number of participants

### Search method (October 2026)

We queried the [OpenNeuro](https://openneuro.org) API for all EEG datasets (467) and kept those with a resting-state task (~90). For the candidates, we read the BIDS files (`*_eeg.json`, `channels.tsv`, BrainVision headers) of a few participants to get the actual channel counts and recording durations. A web search covered datasets hosted elsewhere. Durations below come from a few participants per dataset and should be confirmed on the full data.

### Recommended

| Dataset | N (rest) | Population | Channels | Resting-state protocol | Licence |
|---|---|---|---|---|---|
| **Dortmund Vital Study** ([ds005385](https://openneuro.org/datasets/ds005385); [paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC11387823/)) | 608 (208 with 5-year follow-up) | Healthy adults, 20–70 y | 64 (BrainProducts actiCAP, 1000 Hz, ref. FCz) | 3 min eyes-closed (EC) + 3 min eyes-open (EO), before *and* after a 2-h cognitive battery (12 min per session) | CC0 |
| **HBN-EEG** (Healthy Brain Network, [ds005505](https://openneuro.org/datasets/ds005505)–[ds005516](https://openneuro.org/datasets/ds005516); [paper](https://www.biorxiv.org/content/10.1101/2024.10.03.615261)) | ~2,500 with usable rest (releases 1–10) + release 11 | Children & adolescents, 5–21 y (community sample, incl. psychopathology) | 128 + Cz ref. (EGI GSN 200, 500 Hz) | 5 × (20 s EO + 40 s EC) ≈ 5 min | CC-BY-SA 4.0 |
| **PEARL-Neuro** ([ds004796](https://openneuro.org/datasets/ds004796); [paper](https://doi.org/10.1038/s41597-024-03106-5)) | 79 | Healthy middle-aged adults, 50–63 y (APOE/PICALM genotyped) | 127 + FCz ref. (actiCHamp, 1000 Hz) | 4 min EO then 6 min EC, continuous (~10.5 min) | CC0 |
| **Depression rest** (Cavanagh/Allen, [ds003478](https://openneuro.org/datasets/ds003478)) | 122 | Students, 18–24 y, high vs. low Beck Depression Inventory (BDI) | 64 (500 Hz) | 2 runs (~6–8 min each; at hook-up and ~1 h later), alternating 1-min EO/EC blocks | CC0 |

- **Dortmund Vital Study**: largest adult sample. It also has repeated recordings (pre/post battery, 5-year follow-up) for testing the stability of the structure. Each condition is only 3 min per recording.
- **HBN-EEG**: high density and very large N, which makes it a good replication sample. However, it is developmental, and the eyes-closed data come in 40-s blocks.
- **PEARL-Neuro**: high density, with long continuous single-condition segments, but a modest N.
- **Depression rest**: alternative adult sample. Its README notes that some channels were already interpolated and that HEOG/VEOG may be mislabelled.

### Other candidates

| Dataset | N | Population | Channels | Resting-state protocol | Notes |
|---|---|---|---|---|---|
| **LEMON** (MPI Leipzig, [FCP-INDI](https://fcon_1000.projects.nitrc.org/indi/retro/MPI_LEMON.html); [paper](https://doi.org/10.1038/sdata.2018.308)) | ~216 | Healthy young (20–35 y) & older (59–77 y) adults | 61 + VEOG (2500 Hz, ref. FCz) | 16 × 1-min blocks (8 EC, 8 EO) | Not on OpenNeuro; slightly below 64 channels; widely used benchmark |
| **CHBMP** (Cuban Human Brain Mapping, [LORIS](https://chbmp-open.loris.ca/); [paper](https://doi.org/10.1038/s41597-021-00829-7)) | 282 | Healthy adults, 18–68 y | 64–120 (varies) | EC, EO, hyperventilation, recovery | Registration required |
| **Nencki-Symfonia** ([ds004621](https://openneuro.org/datasets/ds004621)) | 42 | Healthy young adults, 20–34 y | 127 + FCz ref. (1000 Hz) | 10 min EO, continuous | CC0; small N |
| [ds005305](https://openneuro.org/datasets/ds005305) (microstates & executive functions) | 165 (140 final) | Healthy young adults, 18–36 y | 64 (BioSemi, 512 Hz) | ~5.1 min, alternating ~35-s EC/EO blocks | CC0 |
| [ds008037](https://openneuro.org/datasets/ds008037) (working memory & TMS) | 123 | Healthy adults, 18–46 y | 62 (TMS-compatible EasyCap, 1000 Hz) | ~8 min rest | CC0; resting condition (EO/EC) to check |
| **HeartBEAM** ([ds006466](https://openneuro.org/datasets/ds006466)) | 66 | Older adults | 65 (1000 Hz) | 5 min EO + 5 min EC, in a control and a threat-of-shock condition, pre/post sessions | CC0 |
| [ds008763](https://openneuro.org/datasets/ds008763) (autistic traits) | 80 | Students, 19–25 y, high vs. low AQ-10 | 63 + CPz ref. (ANT Neuro, 500 Hz) | 5 min EC + 5 min EO | CC0 |
| [ds004148](https://openneuro.org/datasets/ds004148) (test-retest) | 60 | Students, 18–28 y | 61 (500 Hz) | 5 min EC + 5 min EO, × 3 sessions | CC0; useful for test-retest reliability |
| [ds004902](https://openneuro.org/datasets/ds004902) (sleep deprivation) | 71 | Students, 17–23 y | 61 (500 Hz) | 5 min EO + 5 min EC, × 2 sessions (normal sleep vs. sleep deprived) | CC0 |
| [ds003490](https://openneuro.org/datasets/ds003490) (Parkinson's rest) | 50 (25 PD + 25 controls) | 48–84 y | 64 (500 Hz) | ~9–10 min, × 2 sessions (PD on/off medication) | CC0; clinical sample |

### Excluded (near misses)

- [ds007609](https://openneuro.org/datasets/ds007609): 256 channels (EGI), N = 51, but only ~4.7 min of rest.
- [ds007987](https://openneuro.org/datasets/ds007987): 128 channels (BioSemi), N = 43, several ~5–6.5-min runs of alternating EO/EC.
- [ds004511](https://openneuro.org/datasets/ds004511): 139 channels, ~8.5 min, but N = 45 (deception study).
- [ds006923](https://openneuro.org/datasets/ds006923): 128 channels, N = 140 adolescents (juvenile offenders vs. controls), but 4 min and downsampled to 128 Hz.
- [ds003775](https://openneuro.org/datasets/ds003775) (SRM): 64 channels, N = 111, but 4 min EC.
- [ds002181](https://openneuro.org/datasets/ds002181): 124 channels, N = 226, but 2 min and already band-pass filtered.
- [ds004584](https://openneuro.org/datasets/ds004584), [ds007020](https://openneuro.org/datasets/ds007020), [ds008768](https://openneuro.org/datasets/ds008768): 63-channel Parkinson's cohorts with 3–5.5 min of rest.
- [ds007358](https://openneuro.org/datasets/ds007358): N = 2,000, but 50–62 channels at 128 Hz and 3 min.

### Considerations for the selection

- **Sample size.** EGA estimates a network from correlations between indices across observations. A large N therefore gives a more stable structure, which favours the Dortmund Vital Study and HBN.
- **Segment length.** Many complexity indices depend on signal length and stationarity. Long continuous single-condition segments (PEARL-Neuro, Nencki-Symfonia, ds004148) are preferable to short alternating blocks (HBN: 40 s; ds005305: ~35 s; LEMON and ds003478: 60 s).
- **Condition.** Eyes-open and eyes-closed should be analysed separately, or the comparison used as a robustness check.
