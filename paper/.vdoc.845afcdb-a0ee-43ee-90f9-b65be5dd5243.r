#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#| label: setup
#| include: false

library(tidyverse)
library(easystats)
library(patchwork)

path <- "../data/features/ds005385/"
params <- jsonlite::read_json(paste0(path, "params.json"))
ms <- 1000 / params$sfreq # Duration of a sample
references <- c(average = "Average", mastoids = "Linked mastoids", csd = "CSD")

df <- read.csv(paste0(path, "features.csv"))
# Fuzzy entropy and refined composite multiscale entropy (added on 2026-11-25), computed in a run of their own on
# the same recordings and windows (channels of the 10-20 system), as in analysis/1_parameters.qmd: FuzzyEn with
# n = 2 is the index (Length_FuzzyEn_m4_<L>s); n = 1 and 3 (FuzzyEn_n1, FuzzyEn_n3) only show whether n matters
fuzzy_path <- "../data/features/ds005385_fuzzy/"
fuzzy_index <- \(x) str_replace(x, "Length_FuzzyEn_n2_", "Length_FuzzyEn_")
df <- left_join(df, rename_with(read.csv(paste0(fuzzy_path, "features.csv")), fuzzy_index), by = c("participant_id", "session", "task", "acquisition", "reference", "channel"))
params_fuzzy <- jsonlite::read_json(paste0(fuzzy_path, "params.json"))$fuzzy
new_indices <- c("FuzzyEn", "RCMSEn") # Not in this run's tiers (params$tier_indices); in the tier features of ds005385_tiers (Study 2)
channels <- df |> # Channels present for all references (the mastoid channels are dropped with the mastoid reference)
  summarise(n = n_distinct(reference), .by = channel) |>
  filter(n == n_distinct(df$reference)) |>
  pull(channel)
df <- df |>
  filter(channel %in% channels) |>
  mutate(
    reference = factor(reference, levels = names(references), labels = references),
    task = if_else(task == "EyesClosed", "Eyes closed", "Eyes open")
  )
qc <- read.csv(paste0(path, "qc.csv"))
participants <- read.delim("../data/ds005385/participants.tsv") |>
  filter(participant_id %in% df$participant_id)
# The other participants (Study 3), whose age and sex are compared with the calibration sample's (rules.md)
others <- read.delim("../data/ds005385/participants.tsv") |>
  filter(!participant_id %in% df$participant_id)
samples_age <- wilcox.test(participants$age, others$age, exact = FALSE)
samples_sex <- chisq.test(rbind(table(factor(participants$sex, c("F", "M"))), table(factor(others$sex, c("F", "M")))))
apa_p <- \(p) if (p < 0.001) "< .001" else paste("=", sub("^0", "", sprintf("%.2f", p)))
describe_age <- \(x) sprintf("median age %.0f years", median(x$age))

lengths <- unlist(params$by_length$lengths)
dimensions <- unlist(params$by_length$dimensions)
index_dimensions <- unlist(params$by_length$index_dimensions %||% params$by_length$dimensions) # Of the indices: m = 4 only since 2026-11-04

chosen <- params$complexity$window_length # Window length of the complexity indices (s)

# The rules of the calibration (analysis/rules.md), shared with the reports: plateau_start() (the start
# of the plateau of a false-neighbour curve: the first dimension after which one more dimension removes
# less than 5% of the remaining false neighbours), and the convergence and tiers of the indices
source("../analysis/tiers.R")
df$Dimension_Plateau <- plateau_start(df, "QC_FNN_m") # In the windows of the complexity indices (all channels)
for (L in lengths) { # By length (channels of the 10-20 system; NA in the others)
  df[[paste0("Dimension_Plateau_", L, "s")]] <- plateau_start(df, paste0("QC_FNN_", L, "s_m"))
}
by_length <- filter(df, channel %in% params$by_length$channels) # Channels of the analyses by length

source("../analysis/figures.R") # The figures of the paper are those of the reports (analysis/)

# Formatting of inline values
f2 <- function(x) sprintf("%.2f", x)
f2_range <- function(x) if (f2(min(x)) == f2(max(x))) f2(min(x)) else paste0(f2(min(x)), "–", f2(max(x)))
f0 <- function(x) sprintf("%.0f", x)
and_list <- function(x) { # Lists of names, with the outputs of a function shown as "MFDFA Width" rather than "MFDFA_Width"
  x <- str_replace_all(x, "_", " ")
  if (length(x) < 2) paste(x) else paste0(paste(x[-length(x)], collapse = ", "), " and ", x[length(x)])
}
pc <- function(x, digits = 0) paste0(sprintf(paste0("%.", digits, "f"), 100 * x), "%")
pc_range <- function(x) if (pc(min(x)) == pc(max(x))) pc(min(x)) else paste0(pc(min(x)), "–", pc(max(x)))
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#| label: results-parameters

# Delay (in the windows of the complexity indices, all channels)
delay <- df |>
  mutate(Delay = Embedding_Delay * ms) |>
  summarise(Median = median(Delay, na.rm = TRUE), Low = quantile(Delay, 0.25, na.rm = TRUE), High = quantile(Delay, 0.75, na.rm = TRUE), .by = reference)
delay_by_length <- by_length |> # Largest change of the median delay of a reference across lengths
  select(reference, matches("^Delay_Fraser1986_\\d+s$")) |>
  pivot_longer(-reference, names_to = "length", names_pattern = "(\\d+)s", names_transform = as.integer) |>
  summarise(Median = median(value, na.rm = TRUE) * ms, .by = c(reference, length)) |>
  summarise(Spread = max(Median) - min(Median), .by = reference)

# Dimension: false-neighbour curves in the windows of the indices (all channels; mean of the
# channels of each recording): their floor, and the plateau of the recording-average curves
fnn <- df |>
  summarise(across(matches("^QC_FNN_m\\d+$"), \(x) mean(x, na.rm = TRUE)), .by = c(participant_id, task, acquisition, reference)) |>
  pivot_longer(starts_with("QC_FNN_m"), names_to = "m", names_prefix = "QC_FNN_m", names_transform = as.integer)
fnn_floor <- fnn |>
  summarise(Floor = min(value), .by = c(participant_id, task, acquisition, reference)) |>
  summarise(Floor = median(Floor), .by = task)
recording_plateau <- fnn |>
  pivot_wider(names_from = m, values_from = value, names_prefix = "QC_FNN_m") |>
  plateau_start("QC_FNN_m")
plateau_chosen <- function(m, gain = 0.05) mean(plateau_start(df, "QC_FNN_m", gain) == m, na.rm = TRUE) # Channels, by threshold
elbow_chosen <- function(m) mean(round(df$Dimension_FNN) == m, na.rm = TRUE) # NeuroKit2's criterion
fnn_median <- summarise(fnn, value = median(value), .by = c(task, m)) # Median of the recordings
fnn_closed <- function(m) fnn_median$value[fnn_median$task == "Eyes closed" & fnn_median$m == m]

# Dimension by length (channels of the 10-20 system): the curves (mean of the channels of each
# recording, median across recordings)
fnn_length <- by_length |>
  select(participant_id, task, acquisition, reference, channel, matches("^QC_FNN_\\d+s_m")) |>
  pivot_longer(matches("^QC_FNN_\\d+s_m"), names_to = c("length", "m"), names_pattern = "QC_FNN_(\\d+)s_m(\\d+)", names_transform = as.integer) |>
  summarise(value = mean(value, na.rm = TRUE), .by = c(participant_id, task, acquisition, reference, length, m)) |>
  summarise(value = median(value), .by = c(length, m))
fnn_at <- function(L, m) fnn_length$value[fnn_length$length == L & fnn_length$m == m]
plateau <- function(L, m) mean(by_length[[paste0("Dimension_Plateau_", L, "s")]] == m, na.rm = TRUE)
elbow <- function(L, m) mean(round(by_length[[paste0("Dimension_FNN_", L, "s")]]) == m, na.rm = TRUE) # NeuroKit2's criterion

# Tolerance by length and dimension (channel level)
tolerance <- expand_grid(m = dimensions, length = lengths) |>
  mutate(data = map2(m, length, \(m, L) {
    tibble(
      r = by_length[[sprintf("Tolerance_MaxApEn_m%d_%ds", m, L)]],
      max = by_length[[sprintf("QC_ApEnMax_m%d_%ds", m, L)]],
      at_02 = by_length[[sprintf("QC_ApEn_m%d_%ds_r20", m, L)]]
    )
  })) |>
  unnest(data) |>
  summarise(r = median(r, na.rm = TRUE), max = median(max, na.rm = TRUE), ratio = median(at_02 / max, na.rm = TRUE), at_02 = median(at_02, na.rm = TRUE), .by = c(m, length)) |>
  mutate(heuristic = 0.2811 * (m - 1) + 0.0049 * log(length * params$sfreq) - 0.02 * (m - 1) * log(length * params$sfreq))
tol <- function(m, L, column = "r") tolerance[[column]][tolerance$m == m & tolerance$length == L]
m_chosen <- params$complexity$dimension
m_other <- setdiff(dimensions, m_chosen) # The dimension compared with it
chosen_r <- df$Embedding_Tolerance # In the windows of the indices (all channels)
#
#
#
#| label: fig-parameters
#| fig-cap: "Choice of the Embedding Parameters and Their Dependence on the Window Length"
#| apa-twocolumn: true
#| apa-note: "Each column is a parameter. Top: the curves it is chosen from, in the 8-s windows (the medium tier), with the CSD (the other references give similar curves): the curve of each recording (mean of its channels; grey lines), their median (pink line), and above, the distribution of the optimal values of the channels (the first minimum of the mutual information, the start of the plateau of the false-neighbour curve, and the tolerance at which approximate entropy is maximal, with m = 4). The false-neighbour curves are shifted so that the minimum of each is at 0. Bottom: the optimal values of the channels by window length, with all references, pooled across recordings (half-violins; histograms for the dimension), with their medians (points) and 50% and 90% intervals (lines); the tolerance is that of m = 4. Dashed lines: the values fixed for all signals (bottom: the delay only, since the dimension and the tolerance are estimated at the length of each tier). Dotted line: the usual tolerance of 0.2 SD. The delays (top and bottom) and the mutual information are on a log scale."
#| fig-width: 7
#| fig-height: 8.5
#| warning: false

plot_parameters(df) # analysis/figures.R, also in analysis/1_parameters.qmd (warning: patchwork's "annotation$theme is not a valid theme", harmless)
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#| label: results-fuzzy

# As in analysis/1_parameters.qmd (Width of fuzzy entropy): the optimal widths of the channels (channels of
# the 10-20 system), the widths used by fuzzy entropy by length (those of the first 10 participants), the top
# of the curves of fuzzy approximate entropy (n = 2), and the correlations between the exponents
width_used <- imap(params_fuzzy$widths, \(w, n) tibble(n = as.integer(n), length = as.integer(names(w)), used = unlist(w))) |>
  list_rbind()
fuzzy_widths <- by_length |>
  select(task, reference, starts_with("Tolerance_MaxFuzzyApEn_")) |>
  pivot_longer(starts_with("Tolerance_MaxFuzzyApEn_"), names_to = c("n", "length"), names_pattern = "_n(\\d+)_m\\d+_(\\d+)s", names_transform = as.integer, values_to = "w") |>
  filter(!is.na(w))
width_table <- fuzzy_widths |>
  summarise(Estimated = median(w), .by = c(n, length)) |>
  left_join(width_used, by = c("n", "length")) |>
  mutate(Difference = round(Estimated, 2) - used)
width_at <- \(n, L) f2(width_table$Estimated[width_table$n == n & width_table$length == L])
width_spread <- fuzzy_widths |> # Range of the medians of the conditions and references, at each length (n = 2)
  filter(n == 2) |>
  summarise(w = median(w), .by = c(task, reference, length)) |>
  summarise(spread = max(w) - min(w), .by = length)
fuzzy_top <- by_length |> # Widths within 5% of the maximum of the curve of each recording (mean of its channels), at 8 s
  select(participant_id, task, acquisition, reference, matches("^QC_FuzzyApEn_n2_m\\d+_8s_w")) |>
  pivot_longer(starts_with("QC_FuzzyApEn_"), names_to = "w", names_pattern = "_w(\\d+)$", names_transform = as.integer, values_to = "y") |>
  summarise(y = mean(y, na.rm = TRUE), .by = c(participant_id, task, acquisition, reference, w)) |>
  summarise(low = min(w[y >= 0.95 * max(y)]) / 100, high = max(w[y >= 0.95 * max(y)]) / 100, .by = c(participant_id, task, acquisition, reference))
fuzzy_rho <- length_columns(names(by_length), c("FuzzyEn_n1", "FuzzyEn", "FuzzyEn_n3", "SampEn"), index_dimensions[1], lengths) |>
  (\(columns) length_values(by_length, columns))() |>
  pivot_wider(names_from = Index, values_from = value) |>
  summarise(
    n12 = cor(FuzzyEn_n1, FuzzyEn, method = "spearman"),
    n23 = cor(FuzzyEn, FuzzyEn_n3, method = "spearman"),
    n13 = cor(FuzzyEn_n1, FuzzyEn_n3, method = "spearman"),
    sampen = cor(FuzzyEn, SampEn, method = "spearman"),
    .by = c(task, acquisition, reference, length)
  )
#
#
#
#
#
#
#
#| label: results-windows

# All the indices of the study (those of the tiers), in the order of their description in the Method: the outputs
# of RQA and MFDFA (RQA_OUTPUTS, MFDFA_OUTPUTS in make_features.py) and the other outputs kept as indices (Hjorth's
# mobility, the average entropy of entropy of entropy, FC, NCCE, UDB, RotAsym)
rqa_outputs <- c("Determinism", "L", "Divergence", "Laminarity", "TrappingTime", "VMax", "W", "WEn", "DiagRec")
index_order <- c(
  "SampEn", "ApEn", "K2En", "PermEn", "WPEn", "CPEn", "BubbEn", "IncrEn", "DispEn", "SyDyEn", "SlopEn", "SVDEn", "CoSiEn", "RangEn",
  "KLEn", "DistrEn", "AngEn", "FI", "CD", "LLE", "PhasEn", "GridEn", "DiffEn", "PowEn", "CREn", "SpEn", "AttEn", "RatEn",
  "EnofEn", "AvEn", "MSEn", "MSEnR", "FSI", "HFD", "KFD", "PFD", "DFA", "LZC", "Hjorth", "HjorthMobility", paste0("RQAE_", rqa_outputs),
  paste0("MFDFA_", c("Width", "Peak", "Mean", "Asymmetry", "Fluctuation", "Increment")),
  "CWPEn", "PLZC", "CJS", "MIG", "FC", "Hurst", "SDA", "PSDFD", "NLD", "LL", "SFD", "RR", "DT", "WE", "Trev", "UDB", "RotAsym",
  "CCE", "NCCE", "MSWPEn", "MFDFA_Max", "FuzzyEn", "RCMSEn"
)
label_index <- function(x) {
  x <- str_replace(x, "_m(\\d+)$", " (m = \\1)")
  levels <- unique(x)
  factor(x, levels = levels[order(match(str_remove(levels, " \\(.*"), index_order), levels)])
}
pivot_lengths <- function(data) {
  data |>
    pivot_longer(starts_with("Length_"), names_to = c("Index", "length"), names_pattern = "Length_(.*)_(\\d+)s", names_transform = list(length = as.integer)) |>
    filter(str_remove(Index, "_m\\d+$") %in% index_order) |>
    filter(!str_detect(Index, "_m\\d+$") | str_detect(Index, paste0("_m", index_dimensions[1], "$"))) # Not the m = 5 of the long tier
}

# One value per recording, reference, index and length: mean of the channels' medians across windows
windows <- by_length |>
  select(participant_id, task, acquisition, reference, channel, starts_with("Length_")) |>
  pivot_lengths() |>
  summarise(value = mean(value, na.rm = TRUE), .by = c(participant_id, task, acquisition, reference, Index, length))

# Change of the median value from the shortest to the longest windows, and the part of it from 6 s on,
# relative to the value in the shortest windows
level <- windows |>
  filter(reference == "CSD") |>
  summarise(value = median(value, na.rm = TRUE), .by = c(Index, length)) |>
  pivot_wider(names_from = length, values_from = value, names_prefix = "L") |>
  mutate(
    Change = (.data[[paste0("L", max(lengths))]] - .data[[paste0("L", min(lengths))]]) / abs(.data[[paste0("L", min(lengths))]]),
    Late = (.data[[paste0("L", max(lengths))]] - L6) / abs(.data[[paste0("L", min(lengths))]])
  ) |>
  select(Index, Change, Late)

convergence_reference <- windows |>
  left_join(filter(windows, length == max(lengths)) |> select(-length, longest = value), by = c("participant_id", "task", "acquisition", "reference", "Index")) |>
  filter(length < max(lengths)) |>
  summarise(r = cor(value, longest, method = "spearman", use = "pairwise.complete.obs"), .by = c(task, acquisition, reference, Index, length)) |>
  summarise(r = mean(r, na.rm = TRUE), .by = c(reference, Index, length))
convergence <- summarise(convergence_reference, r = mean(r), .by = c(Index, length))

test_retest <- windows |>
  pivot_wider(names_from = acquisition, values_from = value) |>
  summarise(r = cor(pre, post, method = "spearman", use = "pairwise.complete.obs"), .by = c(task, reference, Index, length)) |>
  summarise(r = mean(r, na.rm = TRUE), .by = c(Index, length))

# Split halves and undefined windows, from the values of each window as summarised on the HPC, where
# they stay (summarise_windows.py: for each recording, reference and half of the recording, the median of
# each channel's windows averaged across channels, and the numbers of windows and of undefined windows)
windows_summary <- data.table::fread(paste0(path, "features_windows.csv.gz")) |>
  as_tibble() |>
  left_join( # FuzzyEn and RCMSEn: their run has the same windows (the same numbers of windows in every row)
    data.table::fread(paste0(fuzzy_path, "features_windows.csv.gz")) |>
      as_tibble() |>
      select(-starts_with("Windows_")) |>
      rename_with(fuzzy_index),
    by = c("participant_id", "session", "task", "acquisition", "reference", "half")
  )
counts <-summarise(windows_summary, across(c(starts_with("Undefined_"), starts_with("Windows_")), sum))
n_windows <- unlist(select(counts, starts_with("Windows_")))

split_half <- windows_summary |>
  select(participant_id, task, acquisition, reference, Half = half, starts_with("Length_")) |>
  pivot_lengths() |>
  filter(length %in% lengths) |>
  pivot_wider(names_from = Half, values_from = value) |>
  summarise(r = cor(first, second, method = "spearman", use = "pairwise.complete.obs"), .by = c(task, acquisition, reference, Index, length)) |>
  mutate(r = 2 * r / (1 + r)) |>
  summarise(r = mean(r, na.rm = TRUE), .by = c(Index, length))

undefined_windows <- counts |>
  select(starts_with("Undefined_")) |>
  rename_with(\(x) str_remove(x, "^Undefined_")) |>
  pivot_lengths() |>
  filter(length %in% lengths) |>
  mutate(value = value / n_windows[paste0("Windows_", length, "s")])
undefined <- function(index, L) undefined_windows$value[undefined_windows$Index == index & undefined_windows$length == L]
entropies <- paste0(rep(c("SampEn", "ApEn", "K2En"), each = length(index_dimensions)), "_m", index_dimensions) # Those with a tolerance in SD
undefined_optimal <- max(map_dbl(lengths, \(L) max(map_dbl(entropies, \(index) undefined(index, L)))))

value_at <- function(data, index, L) data$r[data$Index == index & data$length == L]
range_at <- function(data, indices, L) range(map_dbl(indices, \(index) value_at(data, index, L)))
with_m <- function(index) if_else(paste0(index, "_m", m_chosen) %in% windows$Index, paste0(index, "_m", m_chosen), index) # Chosen dimension
change <- function(index, column = "Change") level[[column]][level$Index == with_m(index)]
pct_change <- function(index, column = "Change") sprintf("%+.0f%%", 100 * change(index, column))
chosen_only <- \(data) filter(data, !str_detect(Index, "_m\\d$") | str_detect(Index, paste0("_m", m_chosen, "$"))) # One version of each index
# The indices that still change by 10% or more (of their value in the shortest windows) from 6 s on, but those whose
# tolerance or width is matched to the length
matched <- c("SampEn", "ApEn", "K2En", "FuzzyEn")
late <- chosen_only(level) |>
  mutate(Index = str_remove(Index, "_m\\d+$")) |>
  filter(abs(Late) >= 0.10, !Index %in% matched) |>
  arrange(desc(Late))
late_list <- \(x) and_list(paste0(x, " (", map_chr(x, pct_change), ", ", map_chr(x, \(i) pct_change(i, "Late")), ")"))

# The rules of the calibration (analysis/rules.md, tiers.R, as in analysis/1_parameters.qmd): the
# convergence of all the indices of the study against the longest windows (lower bound of the bootstrap
# interval, for the worst reference), their tiers, and the parameters of each tier
tier_columns <- length_columns(names(by_length), c(unlist(map(params$tier_indices, "indices")), new_indices), index_dimensions[1], lengths)
tier_values <- length_values(by_length, tier_columns)
tier_convergence <- convergence_rule(tier_values, reference_length = max(lengths))
tiers <- tier_rule(tier_convergence, long_length = params$tiers$long_length)
tier_settings <- tier_parameters(by_length, sort(unique(tiers$Length)), delay = params$embedding$dimension_delay) |>
  left_join(distinct(tiers, Tier, Length), by = "Length")
n_from <- function(L) sum(tiers$converged == L)
in_tier <- function(tier) sort(tiers$Index[tiers$Tier == tier])
setting <- function(tier, column) tier_settings[[column]][tier_settings$Tier == tier]
conv_chosen <- chosen_only(convergence)
retest_range <- function(indices, L) f2_range(range_at(test_retest, with_m(indices), L))
# The indices whose test–retest reliability is lower by 0.10 or more in the longest than in the shortest windows
retest_drop <- chosen_only(test_retest) |>
  filter(length %in% range(lengths)) |>
  mutate(length = if_else(length == min(lengths), "shortest", "longest")) |>
  pivot_wider(names_from = length, values_from = r) |>
  mutate(drop = shortest - longest, Index = str_remove(Index, "_m\\d+$")) |>
  filter(drop >= 0.10) |>
  arrange(desc(drop))
ci_08 <- tanh(atanh(0.8) + c(-1.96, 1.96) / sqrt(nrow(participants) - 3)) # 95% CI of a correlation of 0.8 (Fisher's z)

# Fuzzy entropy and RCMSEn (not in index_order, like the other indices added later): their convergence length,
# the lower bound of their convergence, and their undefined windows
converged_of <- \(index) tiers$converged[tiers$Index == index]
bound_at <- \(index, L) f2(tier_convergence$lower[tier_convergence$Index == index & tier_convergence$length == L])
undefined_any <- \(index, L) counts[[paste0("Undefined_Length_", index, "_", L, "s")]] / n_windows[[paste0("Windows_", L, "s")]]
#
#
#
#
#
#
#
#
#
#
#| label: tbl-windows
#| tbl-cap: "Effect of the Window Length on the Complexity Indices"
#| apa-twocolumn: true
#| apa-note: "All the indices of the study, in the order of the Method (their tiers are in Table 2). Change: change of the median value from 1-s to 16-s windows (CSD), relative to the 1-s value; not given for sample, approximate, Kolmogorov and fuzzy entropy, whose tolerance (or width) is matched to the length. Convergence: rank correlation across participants with the values in 16-s windows (Spearman's ρ), in windows of 1 to 12 s. Reliability: split-half (Spearman–Brown corrected) and test–retest (about 2 h apart) rank correlations, in 8-s windows. Correlations are averaged across conditions, recordings and references. The indices of the embedding use the chosen dimension (m = 4); sample, approximate and Kolmogorov entropy use the optimal tolerance of each length. RQAE: recurrence quantification analysis (Euclidean distance). MFDFA: singularity spectrum of multifractal DFA. Multiscale entropy is undefined in most windows of 2 s or less, and with the rescaled tolerance (MSEnR) in most windows of 4 s or less."

shown_lengths <- setdiff(lengths, max(lengths))
table <- chosen_only(level) |> # The chosen dimension only
  left_join(map(set_names(shown_lengths), \(L) filter(convergence, length == L) |> select(Index, r)) |> list_rbind(names_to = "L") |> pivot_wider(names_from = L, values_from = r), by = "Index") |>
  left_join(filter(split_half, length == chosen) |> select(Index, Split = r), by = "Index") |>
  left_join(filter(test_retest, length == chosen) |> select(Index, Retest = r), by = "Index") |>
  select(-Late) |>
  mutate(
    Change = case_when(
      str_detect(Index, "^(SampEn|ApEn|K2En|FuzzyEn)_") ~ "–", # Confounded with the tolerance (or width), matched to the length
      round(100 * Change) == 0 ~ "0%",
      .default = sprintf("%+.0f%%", 100 * Change)
    ),
    Index = label_index(Index)
  ) |>
  arrange(Index) |>
  mutate(Index = str_remove(as.character(Index), " \\(m = \\d\\)") |> str_replace("_", " ")) # One dimension: "RQAE Determinism"

n_conv <- length(shown_lengths)
tinytable::tt(table, theme = "empty") |>
  tinytable::style_tt(fontsize = 0.75) |> # All the indices on one page: smaller text, tighter rows
  tinytable::theme_latex(inner = "rowsep=0pt,stretch=0.62") |>
  tinytable::group_tt(j = set_names(list(3:(2 + n_conv), (3 + n_conv):(4 + n_conv)), c("Convergence (ρ)", "Reliability (ρ)"))) |>
  tinytable::format_tt(j = 3:(4 + n_conv), digits = 2, num_fmt = "decimal", num_zero = TRUE) |>
  tinytable::format_tt(escape = TRUE)
#
#
#
#
#
#| label: results-tiers

delays <- tier_settings$Delay_median * ms
#
#
#
#
#
#| label: tbl-tiers
#| tbl-cap: "Tiers of the Complexity Indices"
#| apa-twocolumn: true
#| apa-note: "Converged from: the convergence lengths of the indices of the tier (the lower bound of the 95% bootstrap interval of their correlation with the values in 16-s windows above 0.90 from that length on). m: the dimension, the most frequent start of the plateau of the false-neighbour curves at the length of the tier, with the proportion of the channels where it starts there. Tolerance: the median optimal tolerance for that dimension and length, used by sample, approximate and Kolmogorov entropy; fuzzy entropy takes its own width at the length of its tier. The delay is 28 ms in all tiers. The indices are defined in the Method."

tiers |>
  arrange(Tier, Index) |>
  summarise(
    from = { x <- sort(unique(converged)); paste0(paste(x[is.finite(x)], collapse = ", "), if (any(!is.finite(x))) ", none" else "") },
    N = n(),
    Indices = paste(str_replace_all(Index, "_", " "), collapse = ", "),
    .by = Tier
  ) |>
  left_join(tier_settings, by = "Tier") |>
  mutate(m = sprintf("%d (%s)", m, pc(m_share)), Tolerance = f2(Tolerance), Tier = as.character(Tier)) |>
  select(Tier, `Converged from (s)` = from, `Window (s)` = Length, m, `Tolerance (SD)` = Tolerance, N, Indices) |>
  tinytable::tt(theme = "empty", width = c(0.07, 0.09, 0.06, 0.08, 0.08, 0.04, 0.58)) |>
  tinytable::style_tt(fontsize = 0.8) |>
  tinytable::format_tt(escape = TRUE)
#
#
#
#
#
#| label: discussion-study1

n_tier <- function(tier) length(in_tier(tier))
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#| label: method-location

# Each index at the length and dimension of its tier (Study 1), in the channels of the 10-20 system (from
# front to back), in the recordings before the battery; three spectral features for comparison
location_channels <- unlist(params$by_length$channels)
regions <- set_names(c(rep("Frontal", 7), rep("Central", 5), rep("Posterior", 7)), location_channels)
spectral <- c(Freqband_RelPower_Alpha = "Alpha (relative)", Freqband_Power_Alpha = "Alpha (power)", Freqspec_Aperiodic_Exponent = "Aperiodic exponent")
embedded <- unique(tier_columns$Index[tier_columns$embedded])
selected <- tier_columns_at(tiers, tier_settings, embedded, names(df), index_dimensions[1])
location <- by_length |>
  filter(acquisition == "pre") |>
  select(participant_id, task, reference, channel, all_of(c(selected$column, names(spectral)))) |>
  rename_with(\(x) selected$Index[match(x, selected$column)], all_of(selected$column)) |>
  rename_with(\(x) unname(spectral[x]), all_of(names(spectral))) |>
  pivot_longer(-c(participant_id, task, reference, channel), names_to = "Index")

# The correlations between channels across participants, their pairs by region, and the medians of each
# index within and between regions (analysis/figures.R, as in analysis/2_location.qmd)
pairs <- channel_correlations(location, location_channels) |>
  channel_pairs(location_channels, regions)
regional <- regional_medians(pairs)
groups <- c(set_names(rep("Spectral", length(spectral)), spectral), set_names(as.character(selected$Tier), selected$Index))
group_levels <- c("Spectral", "Short", "Medium", "Long")
location_order <- pattern_order(pairs, groups, group_levels)
#
#
#
#
#
#| label: method-rules

# Rules 6 and 7 (analysis/rules.md), as in analysis/2_location.qmd: the tier features (each index at the length,
# delay, dimension and tolerance of its tier, in all channels; computed in a run of their own with the tiers of
# Study 1, so that FuzzyEn and RCMSEn are in them) and the signal-quality features, averaged across the channels
# present for all references, and across those of each region
tier_long <- read.csv("../data/features/ds005385_tiers/features.csv") |>
  select(participant_id, task, acquisition, reference, channel, matches("^(Entropy|Information|Fractal|Complexity)_")) |>
  filter(channel %in% channels) |>
  pivot_longer(-c(participant_id, task, acquisition, reference, channel), names_to = "Index") |>
  mutate(
    Index = sub("^[A-Za-z]+_", "", Index), # Entropy_SampEn -> SampEn
    Region = channel_region(channel), # analysis/tiers.R
    task = if_else(task == "EyesClosed", "Eyes closed", "Eyes open")
  )
region_n <- count(distinct(tier_long, channel, Region), Region) |> with(set_names(n, Region))
whole <- summarise(tier_long, value = mean(value), .by = c(participant_id, task, acquisition, reference, Index))
by_region <- tier_long |>
  summarise(value = mean(value), .by = c(participant_id, task, acquisition, reference, Index, Region)) |>
  bind_rows(mutate(whole, Region = "Whole scalp"))
quality <- df |>
  select(participant_id, task, acquisition, reference, starts_with("Quality_")) |>
  mutate(reference = names(references)[match(as.character(reference), references)]) |>
  pivot_longer(starts_with("Quality_"), names_to = "Feature") |>
  summarise(value = mean(value, na.rm = TRUE), .by = c(participant_id, task, acquisition, reference, Feature))
#
#
#
#
#
#
#
#
#
#| label: results-location

complexity <- filter(pairs, !Index %in% spectral)
by_reference <- complexity |> # Median of the pairs of each index, then across indices
  summarise(rho = median(rho, na.rm = TRUE), .by = c(task, reference, Index)) |>
  summarise(rho = median(rho), .by = c(task, reference))
overall <- \(condition, ref) f2(by_reference$rho[by_reference$task == condition & by_reference$reference == ref])
gap <- regional |>
  filter(!Index %in% spectral) |>
  summarise(rho = median(rho), .by = c(task, reference, Comparison))
gap_of <- \(condition, ref, comparison) f2(gap$rho[gap$task == condition & gap$reference == ref & gap$Comparison == comparison])
between <- regional |>
  filter(!Index %in% spectral, Comparison == "Frontal vs. posterior")
reversed <- filter(between, task == "Eyes closed", reference == "Average", rho < 0) |> arrange(rho)
split_csd <- filter(between, task == "Eyes closed", reference == "CSD", rho < 0.3) |> arrange(rho)
#
#
#
#
#
#| label: fig-regions
#| fig-cap: "Agreement of the Complexity Indices Between Scalp Regions"
#| apa-twocolumn: true
#| apa-note: "For each index (at the length of its tier, eyes closed, before the battery), the median of the rank correlations across participants between the channels within the frontal and within the posterior channels, and between a frontal and a posterior channel, by reference. The indices are grouped by tier, after three spectral features for comparison, and ordered within each group by the similarity of their correlations between channels."
#| fig-width: 7
#| fig-height: 9

plot_regions(regional, "Eyes closed", location_order, groups, group_levels, text_size = 5) # analysis/figures.R, also in analysis/2_location.qmd
#
#
#
#| label: results-rules

# Rule 7 (analysis/tiers.R): the disattenuated correlation between the frontal and posterior values, and the
# regional indices with the CSD (threshold 0.50; 0.80 when the rule was written)
rule7 <- region_rule(by_region)
pattern <- with(region_criteria(rule7, threshold = 0.50), set_names(Pattern, Index))
pattern_original <- with(region_criteria(rule7, threshold = 0.80), set_names(Pattern, Index))
dis <- \(ref, condition) f2(median(rule7$disattenuated[rule7$reference == ref & rule7$task == condition], na.rm = TRUE))
csd7 <- rule7 |>
  filter(reference == "csd") |>
  mutate(task = if_else(task == "Eyes closed", "closed", "open")) |>
  select(Index, task, r, disattenuated) |>
  pivot_wider(names_from = task, values_from = c(r, disattenuated))
regional_indices <- csd7 |>
  filter(pattern[Index] == "Regional") |>
  arrange(pmax(disattenuated_closed, disattenuated_open))
negative <- filter(csd7, r_closed < 0 | r_open < 0)
closed_only <- csd7 |>
  filter(pattern[Index] != "Regional", disattenuated_closed < 0.50) |>
  arrange(disattenuated_closed)
region_reliability <- by_region |>
  filter(reference == "csd") |>
  pivot_wider(names_from = acquisition, values_from = value) |>
  summarise(r = cor(pre, post, method = "spearman"), .by = c(task, Index, Region)) |>
  summarise(r = median(r), .by = c(task, Region))
rel_of <- \(region) f2_range(region_reliability$r[region_reliability$Region == region])

# Rule 6: the criteria for the mastoids and the average reference, against the CSD (2,000 bootstrap samples)
rule6 <- reference_rule(whole, quality)
criteria6 <- reference_criteria(rule6)
med6 <- \(ref, condition, column) f2(median(rule6[[column]][rule6$reference == ref & rule6$task == condition], na.rm = TRUE))
interchangeable <- criteria6 |>
  filter(reference == "mastoids", !flagged) |>
  arrange(desc(lower))
less_reliable <- filter(criteria6, reference == "mastoids", fails_reliability)
noisier <- filter(criteria6, reference == "mastoids", fails_noise)
agreement_region <- by_region |>
  filter(acquisition == "pre", task == "Eyes closed") |>
  pivot_wider(names_from = reference, values_from = value) |>
  summarise(r = cor(mastoids, csd, method = "spearman"), .by = c(Index, Region)) |>
  summarise(r = median(r), .by = Region)
agree_of <- \(region) f2(agreement_region$r[agreement_region$Region == region])
tier_order <- location_order[location_order %in% names(pattern)]
tier_levels <- setdiff(group_levels, "Spectral")
reference_levels <- c("CSD", "Average", "Linked mastoids")
#
#
#
#
#
#| label: fig-disattenuated
#| fig-cap: "Agreement of the Frontal and Posterior Values of the Complexity Indices"
#| apa-twocolumn: true
#| apa-note: "For each index (at the length of its tier, recordings before the battery), the rank correlation across participants between its mean across the frontal and across the posterior channels, divided by the square root of the product of their test–retest reliabilities, by condition and reference. Dashed: the threshold below which an index is regional, which applies to the CSD (0.50); dotted: the threshold written beforehand (0.80). Crosses: values beyond the axis (from low reliabilities), drawn at its limit."
#| fig-width: 7
#| fig-height: 9

rule7 |>
  mutate(reference = factor(references[reference], levels = reference_levels)) |>
  plot_disattenuated(tier_order, groups, tier_levels, text_size = 5) # analysis/figures.R, also in analysis/2_location.qmd
#
#
#
#
#
#| label: fig-references
#| fig-cap: "The Linked Mastoids and the Average Reference Against the CSD"
#| apa-twocolumn: true
#| apa-note: "For each index (whole-scalp values, at the length of its tier), in the worse condition: the lower bound of the 95% bootstrap interval of the rank correlation across participants with the CSD values (recordings before the battery), the test–retest reliability minus that of the CSD values, and the largest absolute rank correlation with the signal-quality features minus that of the CSD values. Dashed: the thresholds of the criteria; hollow points fail them."
#| fig-width: 7
#| fig-height: 9

criteria6 |>
  mutate(reference = factor(references[reference], levels = reference_levels)) |>
  plot_references(tier_order, groups, tier_levels, text_size = 5) # analysis/figures.R, also in analysis/2_location.qmd
#
#
#
#
#
#| label: discussion-study2

worse <- filter(criteria6, reference == "mastoids", fails_reliability | fails_noise) |> arrange(Index)
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#| label: method-structure

# The numbers of Study 3 come from analysis/3_structure.qmd (section Paper Figures), which saves them with the
# figure in paper/figures/: the bootstraps take about an hour, so the paper does not compute them
s3 <- readRDS("figures/structure.rds")
ega <- \(level, column) s3$ega[[column]][s3$ega$Level == level]
community <- \(label) s3$communities[map_lgl(str_split(s3$communities$Label, " / "), \(x) label %in% x), ][1, ]
higher <- \(label) s3$higher[s3$higher$Label == label, ]
H <- \(label) paste0("H", higher(label)$dimension)
signed <- \(x) sub("-", "−", f2(x)) # A true minus sign
band_list <- and_list(sprintf("%s (%s–%s Hz)", tolower(names(params$bands)), map_dbl(params$bands, 1), map_dbl(params$bands, 2)))
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#| label: results-structure

# Redundant sets: the index kept, those dropped, and the rule that decided
rule_phrases <- c(reliability = "more reliable", settings = "fewer settings", time = "at least twice as fast", source = "the other is computed from it", arbitrary = "arbitrarily")
redundant_sets <- s3$redundancy |>
  summarise(kept = Index[Kept], dropped = paste(Index[!Kept], collapse = ", "), rule = Rule[1], .by = Set)

higher_r <- abs(s3$higher_r[upper.tri(s3$higher_r)])
weak <- filter(s3$communities, abs(loading) < 0.20) # In their dimension by default
spectral_low <- filter(s3$communities, Spectral <= 0.5)
quality_high <- arrange(filter(s3$communities, Quality > 0.5), desc(Quality))

# Regional indices kept: whether their frontal and posterior items share a community, and a dimension
regional_split <- s3$items |>
  filter(str_detect(index, "_(Frontal|Posterior)$")) |>
  summarise(communities = n_distinct(community), dimensions = n_distinct(dimension), .by = Base)

# The higher-order dimension of each community (that of most of its items) in each structure: the main one,
# the three other conditions and references, and all participants
families <- s3$solutions |>
  filter(!is.na(dimension)) |>
  left_join(select(s3$items, index, community), by = "index") |>
  count(structure, community, dimension) |>
  slice_max(n, by = c(structure, community), with_ties = FALSE)
dimensions_of <- \(labels) filter(families, community %in% map_chr(labels, \(l) community(l)$community))
together <- \(labels) all(summarise(dimensions_of(labels), n = n_distinct(dimension), .by = structure)$n == 1) # In every structure
apart <- \(a, b) all(map_lgl(unique(families$structure), \(s) { # In every structure
  length(intersect(filter(dimensions_of(a), structure == s)$dimension, filter(dimensions_of(b), structure == s)$dimension)) == 0
}))

# The statements written by hand below hold for this structure: check them, and the prose, if it changes
aperiodic <- c("Roughness", "Persistence", "Recurrence", "Recurrence times", "Timescale")
embedding <- c("Pattern diversity", "Unfolding")
ordinal <- c("Posterior ordinal entropy", "Posterior conditional ordinal entropy")
stopifnot(
  ega("Higher", "Dimensions") == 3, nrow(s3$no_window) == 1, s3$no_window$acquisition == "post",
  identical(tolower(c(higher("Fast-activity diversity")$Marker, higher("Arrhythmicity")$Marker, higher("Aperiodic dynamics")$Marker)), c("relative beta power", "relative alpha power", "aperiodic exponent")),
  setequal(weak$Label, c("Increment patterns", "Temporal asymmetry", "Distribution shape")),
  setequal(spectral_low$Label, c("Temporal asymmetry", "Distribution shape")), community("Distribution shape")$Marker == "Amplitude variability",
  higher("Fast-activity diversity")$Quality == max(s3$higher$Quality),
  community("Frontal ordinal entropy")$dimension != community("Posterior ordinal entropy")$dimension,
  c(community("Recurrence")$dimension, community("Unpredictability")$dimension) == higher("Aperiodic dynamics")$dimension,
  together(aperiodic), together(embedding), together(ordinal), apart(ordinal, aperiodic), apart(ordinal, embedding),
  # Discussion: the number of higher-order dimensions, the least tied community, and the windows of two communities
  range(c(as.numeric(names(s3$higher_ndim)), s3$invariance[["Dimensions (higher)"]], s3$sensitivity$ega$Dimensions[2])) == c(3, 5),
  slice_min(summarise(s3$items, loading = mean(abs(loading)), .by = community), loading)$community == community("Temporal asymmetry")$community,
  str_detect(community("Roughness")$Windows, "^2 s \\(\\d+\\)$"), str_detect(community("Temporal asymmetry")$Windows, "^16 s \\(\\d+\\)$")
)

others <- s3$invariance
range_of <- \(x) paste(unique(range(x)), collapse = "–")
similarity <- unlist(select(s3$reference_similarity, -References))
#
#
#
#
#
#
#
#
#
#
#
#| label: fig-structure
#| fig-cap: "Structure of the Complexity Indices"
#| apa-twocolumn: true
#| apa-note: "Hierarchical EGA of the items in the main condition and reference (eyes closed, CSD). The items (outer nodes) form the lower-order communities (numbered), which form the higher-order dimensions (H1 to H3; colours), with their proposed labels below. Branch width and node size: absolute network loading of an item on its community, and of the score of a community on its dimension; within a community, the items are ordered by it. Green branches: positive loadings; red: negative ones (items scored in the opposite direction to the others). Opacity of the outer nodes: item stability (the proportion of bootstrap samples in which the item fell in its community). Links between the dimensions: correlations between their scores. Frontal and posterior: the two values of a regional index. FNN: false nearest neighbours; RQA: recurrence quantification analysis; MFDFA: singularity spectrum of multifractal DFA; the other abbreviations are those of the Method of Study 1."
#| out-width: 100%

knitr::include_graphics("figures/structure.pdf") # Made by analysis/3_structure.qmd (Paper Figures), which shows it too
#
#
#
#
#
#| label: tbl-structure
#| tbl-cap: "Communities and Higher-Order Dimensions of the Complexity Indices"
#| apa-twocolumn: true
#| apa-note: "The higher-order dimensions (in bold) and their lower-order communities, numbered as in Figure 5, with their proposed labels. Loading: network loading of the score of the community on its dimension. Strongest marker: the spectral or signal-quality feature that the score correlates most with (Pearson's r). R²: share of the variance of the score explained by a linear model of the ten spectral features (the absolute band powers and the spectral parameters), and of the four signal-quality features. Stability: mean item stability of its items (at the higher order for the dimensions)."

marker <- \(name, r) sprintf("%s (%s)", name, signed(r))
structure_table <- bind_rows(
  transmute(s3$higher, dimension, row = 0, Community = paste0("H", dimension, ": ", Label), Loading = "", Marker = marker(Marker, r), Spectral, Quality, Stability),
  transmute(mutate(s3$communities, row = row_number()), dimension, row, Community = paste0(community, ". ", Label), Loading = signed(loading), Marker = marker(Marker, r), Spectral, Quality, Stability)
) |>
  arrange(match(dimension, s3$higher$dimension), row)

structure_table |>
  select(Community, Loading, `Strongest marker (r)` = Marker, `R² (spectrum)` = Spectral, `R² (quality)` = Quality, Stability) |>
  tinytable::tt(theme = "empty", width = c(0.32, 0.08, 0.27, 0.12, 0.11, 0.10)) |>
  tinytable::style_tt(fontsize = 0.8) |>
  tinytable::style_tt(i = which(structure_table$row == 0), bold = TRUE) |>
  tinytable::format_tt(j = 4:6, digits = 2, num_fmt = "decimal", num_zero = TRUE) |>
  tinytable::format_tt(escape = TRUE)
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#| label: discussion-chaos

# Comparison with the simulations of The Structure of Chaos (Makowski et al., 2022: 13 varimax factors of 112 indices;
# its manuscript, analysis code and loadings figure are in Studies/2022/ComplexityStructure). The 12 indices it
# proposed, as in its analysis code (the increment of the MFDFA spectrum); its abstract lists the fluctuation instead
chaos <- c("CWPEn", "LL", "BubbEn", "MSWPEn", "MFDFA_Max", "Hjorth", "SVDEn", "MFDFA_Width", "MFDFA_Mean", "MFDFA_Peak", "MFDFA_Increment", "AttEn")
chaos_abstract <- replace(chaos, chaos == "MFDFA_Increment", "MFDFA_Fluctuation")
item_base <- \(x) sub("_(Frontal|Posterior)$", "", sub("^[A-Za-z]+_", "", x)) # "Entropy_CWPEn_Frontal" -> "CWPEn"
replaced <- filter(mutate(s3$redundancy, kept = Index[Kept], .by = Set), !Kept) # A dropped index, and the one kept in its place
items_of <- \(indices) filter(s3$items, item_base(index) %in% if_else(indices %in% replaced$Index, replaced$kept[match(indices, replaced$Index)], indices))
covered <- unique(items_of(chaos)$community)
covered_abstract <- unique(items_of(chaos_abstract)$community)
uncovered <- filter(s3$communities, !community %in% union(covered, items_of(chaos_abstract)$community)) # In neither list
near <- filter(s3$close, (a %in% uncovered$Label) != (b %in% uncovered$Label)) # Close (|r| >= 0.90) to a covered community
near <- intersect(c(near$a, near$b), uncovered$Label)

# The statements written by hand below hold for this structure: check them if it changes
in_community <- \(indices, label) all(items_of(indices)$community == community(label)$community)
in_dimension <- \(indices, label) all(items_of(indices)$dimension == higher(label)$dimension)
sign_of <- \(index) sign(items_of(index)$loading)
stopifnot(
  # The contrast of the first simulated factor: roughness and unpredictability against persistence and recurrence
  in_community(c("LL", "KFD", "SFD", "LZC"), "Roughness"), in_community("SampEn", "Unpredictability"),
  in_community(c("DFA", "MFDFA_Mean", "MFDFA_Peak"), "Persistence"),
  sign(community("Roughness")$loading) == sign(community("Unpredictability")$loading),
  sign(community("Persistence")$loading) == sign(community("Recurrence")$loading),
  sign(community("Roughness")$loading) != sign(community("Persistence")$loading),
  community("Roughness")$Marker == "Relative gamma power",
  # The ordinal entropies, SVD entropy against Fisher information and cosine similarity entropy, the binned distributions
  all(items_of(c("PermEn", "WPEn", "CPEn", "CWPEn"))$community %in% map_chr(c("Frontal ordinal entropy", ordinal), \(l) community(l)$community)),
  in_community(c("SVDEn", "FI", "CoSiEn"), "Pattern diversity"), sign_of("SVDEn") != sign_of("FI"), sign_of("SVDEn") != sign_of("CoSiEn"),
  in_community(c("GridEn", "DistrEn", "FSI"), "Distribution shape"),
  # What the EEG split or moved
  in_community(c("PFD", "HFD", "AttEn", "MFDFA_Max", "MFDFA_Increment", "MFDFA_Width"), "Extrema density"),
  community("Extrema density")$dimension == higher("Arrhythmicity")$dimension,
  in_community(c("DispEn", "SyDyEn"), "Pattern diversity"), in_community("MIG", "Unfolding"),
  in_dimension(c("RQAE_TrappingTime", "RQAE_Determinism", "RQAE_L", "RQAE_VMax", "Hjorth", "CD", "DiffEn", "KLEn"), "Aperiodic dynamics"),
  in_community("MSWPEn", "Unpredictability"),
  in_dimension("BubbEn", "Arrhythmicity"), community("Posterior ordinal entropy")$dimension == higher("Arrhythmicity")$dimension,
  in_dimension("PhasEn", "Fast-activity diversity"), community("Frontal ordinal entropy")$dimension == higher("Fast-activity diversity")$dimension,
  # The twelve indices: the three dimensions and families, and where several of them fall together
  n_distinct(items_of(chaos)$dimension) == 3,
  all(map_lgl(list(aperiodic, embedding, ordinal), \(f) any(map_chr(f, \(l) community(l)$community) %in% covered))),
  in_community(c("MFDFA_Mean", "MFDFA_Peak"), "Persistence")
)
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
