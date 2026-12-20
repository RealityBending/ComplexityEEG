# ComplexityEEG

**Recommendations for Complexity Neuroscience: How to Compute and Choose Entropy, Fractal and Nonlinear Indices for Resting-State EEG**

A complete first draft of the paper is in [paper/manuscript.pdf](paper/manuscript.pdf) (December 2026; not yet peer reviewed). Its source is [paper/manuscript.qmd](paper/manuscript.qmd), and the analyses behind it are in four reports in [analysis/](analysis/), which are its supplementary materials.

## Aim

Many indices quantify the "complexity" of physiological signals: **entropy** measures (e.g., sample, permutation, multiscale entropy), **fractal dimensions** (e.g., Higuchi, Katz, DFA), and **information** and other nonlinear measures (e.g., Fisher information, Lempel-Ziv complexity, recurrence quantification analysis). They are often used interchangeably, each depends on settings whose impact is rarely examined, and it is unclear which properties of the signal they capture.

This project examines these choices on human resting-state EEG and ends in a set of practical recommendations: how to compute the indices (parameters, window length), on which channels and with which reference, and which few indices to choose. It follows [*The Structure of Chaos*](https://github.com/DominiqueMakowski/ComplexityStructure) ([Makowski et al., 2022](https://www.mdpi.com/1099-4300/24/8/1036)), which compared 112 complexity indices computed with [NeuroKit2](https://github.com/neuropsychology/NeuroKit) on simulated signals.

## Design

80 complexity indices (and 5 parameters of the time-delay embedding) were computed with NeuroKit2 on the resting-state EEG (eyes closed and open, 64 channels) of the 608 adults of the [Dortmund Vital Study](https://openneuro.org/datasets/ds005385). Each choice was judged by what it does to the differences between participants. The parameters were chosen on a calibration sample (the first 108 participants) and the structure was estimated on the other 500, so that it was not tested on the data the parameters were chosen on. The rules of each step were written down before it was run ([analysis/rules.md](analysis/rules.md)).

| Study | Question | Data | Report |
|---|---|---|---|
| 1 | The embedding parameters (delay, dimension, tolerance) and the window length of each index | 108 participants | [1_parameters.qmd](analysis/1_parameters.qmd) |
| 2 | Scalp locations and references: can an index be averaged across the scalp, and are the linked mastoids good enough? | 108 participants | [2_location.qmd](analysis/2_location.qmd) |
| 3 | The structure of the indices (hierarchical Exploratory Graph Analysis), and a selection of indices that covers it | 500 participants (all 608 as a sensitivity analysis) | [3_structure.qmd](analysis/3_structure.qmd) |
| 4 | Replication of Studies 1–3 on an independent dataset, with everything applied unchanged | 156 adults of [PREDICT](https://openneuro.org/datasets/ds005486) | [4_replication.qmd](analysis/4_replication.qmd) |

## Main findings

- **Window length and parameters.** The indices need windows of different lengths, so they fall into three tiers, each computed at its own length with the dimension and tolerance estimated there (not NeuroKit2's elbow or the usual 0.2 SD). The delay is 28 ms (the first minimum of the mutual information) at all lengths. These parameters can be fixed for all participants, conditions and references.

  | Tier | Window | Dimension *m* | Tolerance *r* (SD) | Indices |
  |---|---|---|---|---|
  | Short | 2 s | 4 | 0.68 | 47 |
  | Medium | 8 s | 4 | 0.51 (fuzzy entropy: width 0.26) | 23 |
  | Long | 16 s | 5 | 0.60 | 10 |

- **Reference and channels.** The reference changes what an index measures more than how well. With a shared reference (the linked mastoids or the average), the frontal and posterior values of an index order the participants alike, so a whole-scalp mean is warranted. With the current source density (CSD), which estimates local activity, 13 indices are regional and need separate frontal and posterior values. Use the CSD with high-density montages and the linked mastoids with low-density ones, report the reference, and never compare or pool values across references.
- **Which indices.** The indices form 17 communities, most of which follow the power spectrum (e.g., its slope, the alpha rhythm, fast activity). One index per community gives 17 recommended indices, which explain a median of 97% of the variance of the other indices; a minimal set of 6 explains 92%: **line length (LL), sample entropy (SampEn), Fisher information (FI), attention entropy (AttEn), conditional permutation entropy (posterior CPEn) and the up–down balance (posterior UDB)**. The other 11 are phase entropy, weighted permutation entropy (frontal), the false-neighbour floor (an embedding parameter), permutation entropy (posterior), bubble entropy, increment entropy (posterior), standardized dispersion analysis (SDA), differential entropy, the Hurst exponent, and the recurrence time entropy and trapping time of recurrence quantification analysis. They cover the indices of healthy adults at rest; whether they are the most useful indices for states of consciousness or clinical groups remains to be shown.
- **Replication.** On PREDICT, 18 of the 23 tests replicated. The parameters of the tiers were the same, and the recommended indices covered the other indices as well as in the original data, while the partition of the indices into communities (with the CSD) did not replicate.

<p align="center"><img src="paper/figures/structure.png" width="650" alt="The structure of the complexity indices"></p>

*The structure of the complexity indices (Study 3): three higher-order dimensions (fast-activity diversity, arrhythmicity, smoothness), the 17 communities of indices (numbered nodes, labelled below the tree) and the indices (leaves). Dashed outlines: the families of communities that stay together across conditions and references.*

## Repository

- [paper/](paper/): the manuscript ([manuscript.qmd](paper/manuscript.qmd), rendered to [manuscript.pdf](paper/manuscript.pdf) with the lab's apaquasi template), its [bibliography](paper/bibliography.bib), and the figures and numbers of Studies 3 and 4 ([paper/figures/](paper/figures/)), which their reports save since their bootstraps are too slow to run when the paper is rendered.
- [analysis/](analysis/):
  - [make_features.py](analysis/make_features.py): preprocessing (MNE, autoreject) and feature extraction (NeuroKit2), recording by recording, streamed from OpenNeuro. [download_data.py](analysis/download_data.py) downloads a local copy, [time_indices.py](analysis/time_indices.py) times the indices, and [summarise_windows.py](analysis/summarise_windows.py) reduces the values of each window, which stay on the HPC, to the summaries the reports read.
  - The four reports (`.qmd`, rendered to self-contained `.html`), and the R code they share with the paper: [tiers.R](analysis/tiers.R) (the rules of [rules.md](analysis/rules.md)) and [figures.R](analysis/figures.R) (the figures of the paper, also shown in the reports).
  - [indices.md](analysis/indices.md) and [indices.csv](analysis/indices.csv): the indices, with their NeuroKit2 calls, settings and references, and the audit of their code.
  - [workflow.dot](analysis/workflow.dot): the flowchart of the workflow, shown at the top of each report (downloadable as SVG or PNG).
  - [server/](analysis/server/): running the feature extraction on Artemis, the University of Sussex HPC.
- [AGENTS.md](AGENTS.md): the detailed log of the pipeline, the runs and the decisions, and the review of candidate datasets. [TODO.md](TODO.md): what is left.

## Reproducing the analysis

The scripts are run from the repository root. Python needs `mne`, `autoreject`, `scikit-learn`, `pandas`, `joblib`, `fooof` (1.1.1), `pycatch22` (1.0.2) and NeuroKit2 from a pinned commit of its GitHub `dev` branch (versions in [analysis/server/requirements.txt](analysis/server/requirements.txt)). R needs `tidyverse`, `easystats`, `data.table`, `EGAnet` (2.4.1), `ggdist`, `ggside`, `ggraph`, `ggforce`, `ggtext`, `ggrepel`, `patchwork`, `tinytable` and `matrixStats`; the paper is rendered with Quarto and LuaLaTeX.

**1. Features.** The full computation took several thousand CPU-hours, so it was run on the HPC as array jobs through [analysis/server/hpc](analysis/server/hpc) (e.g., `bash analysis/server/hpc passes ...`, which splits the feature functions into parallel passes that share the cached clean epochs of each recording). Each new set of features was run into its own output directory, which the reports read from `data/features/` (not versioned) and join on the recordings; the exact commands are in [AGENTS.md](AGENTS.md).

| Directory | What it holds |
|---|---|
| `ds005385` | Calibration sample (108 participants): spectral, signal-quality and embedding features, parameters and indices by window length |
| `ds005385_fuzzy`, `ds005385_lz_lengths` | Fuzzy entropy, RCMSEn and the Lempel-Ziv complexities by window length (108) |
| `ds005385_tiers` | The indices at their tier, in all channels (108) |
| `ds005385_study3`, `ds005385_lz_tiers` | All features of the 608 participants |
| `ds005385_catch22` | The catch22 descriptors (608), external markers of the structure |
| `ds005486`, `ds005486_lz_lengths`, `ds005486_lz_tiers` | PREDICT |

A small run works locally too:

```bash
python analysis/make_features.py --dataset ds005385 --n-subjects 10 --session ses-1
```

**2. Reports, then the paper**, in this order (Study 4 reads the results of Study 3, and the paper those of both):

```bash
quarto render analysis/1_parameters.qmd
quarto render analysis/2_location.qmd
quarto render analysis/3_structure.qmd     # about 1 h without its cache
quarto render analysis/4_replication.qmd   # about 25 min without its cache
quarto render paper/manuscript.qmd
```

The numbers in the text of the reports and the paper are computed when they are rendered, and the paper checks the statements written by hand against them (`stopifnot()`).

## Data

Both datasets are open (CC0) on OpenNeuro:

- [Dortmund Vital Study](https://openneuro.org/datasets/ds005385) (ds005385; [Getzmann et al., 2024](https://pmc.ncbi.nlm.nih.gov/articles/PMC11387823/)): 608 healthy adults aged 20–70, 64 channels, 3 min with the eyes closed and 3 min with the eyes open, before and after a 2-h cognitive battery (used here for the test–retest reliability).
- [PREDICT](https://openneuro.org/datasets/ds005486) (ds005486): healthy adults aged 18–44, 63 channels, 5 min with the eyes closed, recorded on day 0 and, for most participants, again on day 2 (used for the test–retest reliability).
