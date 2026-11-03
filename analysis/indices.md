# Indices

The indices currently in the study, by family (the prefix of their column in `features.csv`). Each is computed per channel and reference (average, linked mastoids, CSD), and averaged across channels in `2_structure.qmd`. Settings are in `PARAMS` ([make_features.py](make_features.py)).

✅: the algorithm (NeuroKit2's code) has been audited for correctness and efficiency (2026-11-03), against independent implementations of the published definitions, known values and EEG windows.

## Frequency-based

From the power spectrum (Welch, one 2-s window per epoch, averaged across epochs), in all channels.

**Band power** (`Freqband_`), in delta (1–4 Hz), theta (4–8 Hz), alpha (8–13 Hz), beta (13–30 Hz) and gamma (30–45 Hz):

- **Absolute power** (`Freqband_Power_<band>`): log10 µV², or (µV/m²)² with the CSD.
- **Relative power** (`Freqband_RelPower_<band>`): proportion of the total power (1–45 Hz). The five sum to 1.

**Spectral parameters** (`Freqspec_`), from FOOOF (2–40 Hz, aperiodic component without a knee):

- **Aperiodic offset** (`Freqspec_Aperiodic_Offset`)
- **Aperiodic exponent** (`Freqspec_Aperiodic_Exponent`)
- **Alpha peak frequency** (`Freqspec_AlphaPeak_Frequency`): of the largest peak in 7–14 Hz; missing without a peak.
- **Alpha peak power** (`Freqspec_AlphaPeak_Power`): above the aperiodic component; 0 without a peak.
- **Alpha peak bandwidth** (`Freqspec_AlphaPeak_Bandwidth`): missing without a peak.

## Complexity indices

For now, the 12 indices of the analysis by length (`complexity_by_length()`), in its 8-s windows with m = 5, renamed by type in `2_structure.qmd`. Windows of consecutive clean epochs, standardized (so that a tolerance in the units of the signal is in SD); median across windows; only the 19 channels of the 10–20 system. The final complexity function, not implemented yet, will keep these names.

Each index gives the NeuroKit2 call with the settings that differ from its defaults, the defaults in brackets; the settings not given are the defaults. The delay of 7 samples is 28 ms at 250 Hz.

The audit (✅) is of NeuroKit2's `dev` from commit e3ef4f3 (2026-11-03), which fixed what it found in sample and approximate entropy, Lempel-Ziv complexity, the Petrosian fractal dimension and DFA, and added the Theiler window of the correlation dimension (and corrected the docstrings of Fisher information, Hjorth, Katz, DFA and the correlation dimension). The values computed so far used the pinned commit 40347c3 (2026-11-01), before these fixes and before that of the radii of the correlation dimension (9eab49a, 2026-11-02). Those of sample and approximate entropy, the correlation dimension, the Petrosian fractal dimension and DFA change, so the indices must be recomputed after updating the pin.

### Entropy (`Entropy_`)

- ✅ **Sample entropy** (`Entropy_SampEn`): `entropy_sample(delay=7, dimension=5, tolerance=0.66)` [`delay=1`, `dimension=2`, `tolerance="sd"`, i.e., 0.2 SD].
- ✅ **Approximate entropy** (`Entropy_ApEn`): `entropy_approximate(delay=7, dimension=5, tolerance=0.66)` [`delay=1`, `dimension=2`, `tolerance="sd"`, i.e., 0.2 SD].
- ✅ **Permutation entropy** (`Entropy_PermEn`): `entropy_permutation(delay=7, dimension=5)` [`delay=1`, `dimension=3`]. Normalized by log2(m!) (the default `corrected=True`).
- ✅ **SVD entropy** (`Entropy_SVDEn`): `entropy_svd(delay=7, dimension=5)` [`delay=1`, `dimension=2`].

### Information (`Information_`)

- ✅ **Fisher information** (`Information_FI`): `fisher_information(delay=7, dimension=5)` [`delay=1`, `dimension=2`].

### Fractal dimension (`Fractal_`)

- ✅ **Correlation dimension** (`Fractal_CD`): `fractal_correlation(delay=7, dimension=5, radius=16)` [`delay=1`, `dimension=2`, `radius=64`]. The 16 radii are spread geometrically over 2.5–50% of the largest distance between vectors.
  - We will likely use a Theiler window, a non-default setting (`theiler=7`, the delay, or `theiler=28`, the delay × (m − 1), the time span of a vector, beyond which two vectors share no sample) [`theiler=0`]: it leaves out the pairs of vectors at most *w* samples apart, which are close because of the autocorrelation of the signal rather than the geometry of its attractor (Theiler, 1986). In EEG, w = 7–56 samples raised it by 0.24–0.27 in 8-s windows and 0.45–0.64 in 2-s windows, and changed its ranking across windows (r = 0.73–0.76 with the values without a window at 8 s, 0.43–0.96 at 2 s), so its link with the aperiodic exponent in 2-s windows may come from these pairs. Not decided.
  - The radii also reach beyond the scaling region, which lowers the estimate (the Lorenz attractor gives 1.56, against 1.87 with radii of 1–10% of the largest distance and 2.05 in the literature). It is an index here rather than an estimate of the dimension of an attractor.
- ✅ **Higuchi fractal dimension** (`Fractal_HFD`): `fractal_higuchi(k_max=10)` [`k_max="default"`, optimized for each signal by `complexity_k()`, which is slow].
- ✅ **Katz fractal dimension** (`Fractal_KFD`): `fractal_katz()` (no settings). It uses the distances between successive values, ignoring time (as antropy and MNE-features), rather than Katz's (1988) distances between the points of the waveform, which depend on the units of the amplitude. It is therefore not bounded by 2 (1.6–3.1 in EEG windows), and it grows with the length of the signal. The largest distance is taken from the first sample, so starting an 8-s window 0–9 samples later changes it by 0.10 (SD), against 0.18 between windows.
- ✅ **Petrosian fractal dimension** (`Fractal_PFD`): `fractal_petrosian()` (default `symbolize="C"`: the sign changes of the first differences). At a fixed length, it is a monotonic function of the number of local extrema (1.007–1.014 in EEG windows).
- ✅ **Detrended fluctuation analysis** (`Fractal_DFA`): `fractal_dfa(scale=[10, 12, 15, 19, 25, 31, 39, 50])` [`scale="default"`: from 10 samples to a tenth of the length, so that it grows with the length]. The 8 scales are log-spaced over 10–50 samples (40–200 ms), with 50% overlapping windows (the default `overlap=True`) and linear detrending (`order=1`).

### Other complexity (`Complexity_`)

- ✅ **Lempel-Ziv complexity** (`Complexity_LZC`): `complexity_lempelziv()` (default `symbolize="mean"`: binarized at the mean; normalized by n / log2(n)).
  - To consider for this study: binarize at the median (`symbolize="median"`), a non-default setting. The median gives as many 0s as 1s and is robust to outliers. In 60 EEG windows of sub-001 (eyes closed), 47–57% of the samples were above the mean, and the median changed LZC by up to 0.07 in 2-s windows and 0.03 in 8-s windows (r = 0.92 and 0.97 across windows). Not decided.
- ✅ **Hjorth complexity** (`Complexity_Hjorth`): `complexity_hjorth()` (no settings). The derivatives are differences between consecutive samples.

## Embedding features (`Embedding_`)

How each signal relates to the parameters fixed for the population, from `embedding_features()`: in the 8-s windows (standardized), all channels, with the fixed delay (28 ms) and m = 5; median across windows.

- **Optimal delay** (`Embedding_Delay`): first local minimum of the mutual information, in samples.
- **False-neighbour slope** (`Embedding_FNN_Slope`): steepest slope of the false-neighbour curve up to m = 5 (log10 proportion per dimension).
- **False-neighbour floor** (`Embedding_FNN_Floor`): proportion of false neighbours left at m = 5.
- **Optimal tolerance** (`Embedding_Tolerance`): tolerance at which approximate entropy is maximal, in SD.
- **Maximal approximate entropy** (`Embedding_ApEnMax`): that maximum.

## Signal quality (`Quality_`)

External markers of noise rather than indices of brain activity, from `signal_quality()`, in all channels: an index or cluster that correlates with them captures, or is sensitive to, noise.

- **Interpolated** (`Quality_Interpolated`): proportion of kept epochs in which the channel was interpolated (by autoreject, or as a bad channel).
- **Kurtosis** (`Quality_Kurtosis`): of the signal, median across epochs (transients).
- **Amplitude variability** (`Quality_AmplitudeVariability`): SD across epochs of the log10 amplitude (bursts, drifts).
- **Rejected epochs** (`Quality_RejectedEpochs`): proportion of rejected epochs of the recording (the same for all channels).

## Not included

- **Classic band-power markers** (frontal alpha asymmetry, theta/beta ratio, alpha reactivity): differences of log band powers already in `Freqband_`, so they would only add redundancy (see AGENTS.md).
- **Parameter estimates and diagnostics** (`Delay_`, `Dimension_`, `Tolerance_`, `QC_`), and the indices at other lengths or dimensions (`Length_`, `LengthR02_`): left out of the matrices in `2_structure.qmd`.
