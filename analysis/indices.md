# Indices

The indices currently in the study, by family (the prefix of their column in `features.csv`). Each is computed per channel and reference (average, linked mastoids, CSD), and averaged across channels in `2_structure.qmd`. Settings are in `PARAMS` ([make_features.py](make_features.py)).

✅: the algorithm (NeuroKit2's code) has been audited for correctness and efficiency.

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

For now, the 12 indices of the analysis by length (`complexity_by_length()`), in its 8-s windows with m = 5, renamed by type in `2_structure.qmd`. Windows of consecutive clean epochs, standardized; median across windows; only the 19 channels of the 10–20 system. The indices that use the embedding have a fixed delay of 28 ms (7 samples) and m = 5. The final complexity function, not implemented yet, will keep these names.

### Entropy (`Entropy_`)

- **Sample entropy** (`Entropy_SampEn`): tolerance 0.66 SD.
- **Approximate entropy** (`Entropy_ApEn`): tolerance 0.66 SD.
- **Permutation entropy** (`Entropy_PermEn`)
- **SVD entropy** (`Entropy_SVDEn`)

### Information (`Information_`)

- ✅ **Fisher information** (`Information_FI`)

### Fractal dimension (`Fractal_`)

- **Correlation dimension** (`Fractal_CD`): embedded (28 ms, m = 5), 16 radii.
- **Higuchi fractal dimension** (`Fractal_HFD`): k_max fixed at 10.
- **Katz fractal dimension** (`Fractal_KFD`)
- **Petrosian fractal dimension** (`Fractal_PFD`)
- **Detrended fluctuation analysis** (`Fractal_DFA`): scaling exponent, over 8 log-spaced scales of 10–50 samples (40–200 ms), fixed.

### Other complexity (`Complexity_`)

- **Lempel-Ziv complexity** (`Complexity_LZC`): signal binarized at its mean.
- **Hjorth complexity** (`Complexity_Hjorth`)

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
