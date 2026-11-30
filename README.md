# ComplexityEEG

## Aim

Many indices have been proposed to quantify the "complexity" of physiological signals: **entropy** measures (e.g., approximate, sample, permutation, multiscale, spectral entropy), **fractal dimensions** (e.g., Higuchi, Katz, Petrosian, DFA), and **information** measures (e.g., Fisher information, Lempel-Ziv complexity). These indices are often used interchangeably, but it is unclear how much they overlap and which distinct properties of the signal they capture.

This project studies the **structure of complexity indices computed on human resting-state EEG**. We will use **Exploratory Graph Analysis (EGA)** to estimate how many dimensions underlie these indices, which indices cluster together, and how robust this structure is (e.g., across datasets, recording conditions, scalp locations and EEG references).

This study is a follow-up of [*The Structure of Chaos*](https://github.com/DominiqueMakowski/ComplexityStructure) ([Makowski et al., 2022](https://www.mdpi.com/1099-4300/24/8/1036)). That study compared 112 complexity indices computed with NeuroKit2 on generated signals varying in noise, length and frequency spectrum, and proposed a parsimonious subset of 12 indices. Here, we examine the structure of complexity indices in real human EEG signals.

## Roadmap

1. **Identify suitable open-access datasets** *(in progress)*
2. Preprocess the resting-state recordings and compute the complexity indices *(the calibration sample: the first 108 participants of the [Dortmund Vital Study](https://openneuro.org/datasets/ds005385))*
3. Choose the parameters of the complexity indices and the window length of each tier of indices (Study 1, [analysis/1_parameters.qmd](analysis/1_parameters.qmd)) on the calibration sample, by rules written beforehand ([analysis/rules.md](analysis/rules.md))
4. Compare the indices between scalp locations and references (Study 2, [analysis/2_location.qmd](analysis/2_location.qmd)), on the calibration sample
5. Estimate the structure of the indices with EGA and assess its stability (Study 3, [analysis/3_structure.qmd](analysis/3_structure.qmd)), on the other 500 participants *(pipeline: bootstrapped hierarchical EGA in one condition and reference, and its invariance in the others)*
6. Replicate the main findings on an independent dataset, [PREDICT](https://openneuro.org/datasets/ds005486) (Study 4, [analysis/4_replication.qmd](analysis/4_replication.qmd)), with everything decided in Studies 1–3 applied unchanged, by rules written beforehand ([analysis/rules.md](analysis/rules.md))

The paper ([paper/manuscript.qmd](paper/manuscript.qmd)) has Studies 1–3, one per report; Study 4 is to come.

## Usage

The scripts are in [analysis/](analysis/) and are run from the repository root. The Python dependencies are `mne`, `autoreject`, `scikit-learn`, `pandas`, `joblib`, `fooof` (1.1.1) and `neurokit2`. The R dependencies are `tidyverse`, `easystats`, `lme4`, `ggdist`, `ggside`, `EGAnet`, `ggraph` and `data.table`. The values of each window stay on the HPC; [analysis/summarise_windows.py](analysis/summarise_windows.py) reduces them to the summaries the reports read.

```bash
# 1. Preprocess the recordings and extract features (streamed from OpenNeuro)
python analysis/make_features.py --dataset ds005385 --n-subjects 10 --session ses-1

# 2. Choose the parameters of the complexity indices
quarto render analysis/1_parameters.qmd

# 3. Compare the indices between scalp locations
quarto render analysis/2_location.qmd

# 4. Time the complexity indices (on a local copy, downloaded with analysis/download_data.py), then analyse their structure
python analysis/time_indices.py --bids data/ds005385 --n-recordings 2
quarto render analysis/3_structure.qmd

# 5. Replicate on PREDICT (after 3_structure.qmd, whose results it reads from paper/figures/structure.rds)
python analysis/make_features.py --dataset ds005486 --session ses-00 ses-02
quarto render analysis/4_replication.qmd
```

For the full datasets, the feature extraction runs on the University of Sussex HPC (Artemis) as array jobs, through [analysis/server/hpc](analysis/server/hpc) (e.g., `bash analysis/server/hpc run --dataset ds005385`, or `bash analysis/server/hpc passes ...` to split the feature functions into parallel passes that share the cached clean epochs of each recording).

The workflow is summarised in a flowchart at the top of each report (source: [analysis/workflow.dot](analysis/workflow.dot)), which can be downloaded as SVG or PNG. The details of the pipeline and the review of candidate datasets are in [AGENTS.md](AGENTS.md).
