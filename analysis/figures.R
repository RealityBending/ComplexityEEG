# Figures shared by the reports (analysis/1_parameters.qmd, analysis/2_location.qmd) and the paper
# (paper/manuscript.qmd), so that the figures of the paper are those of the reports. Sourced by them,
# after the tidyverse and easystats are loaded.

# Curves (columns <curve><x>) averaged across the channels of each recording, and the optimal values:
# per channel, and per recording (median across channels) placed on its curve. With floor = TRUE, each
# curve is shifted so that its minimum is at 0
get_curves <- function(data, curve, optimum, scale = 1, floor = FALSE) {
  keys <- c("participant_id", "task", "acquisition", "reference")
  curves <- data |>
    select(all_of(keys), starts_with(curve)) |> # Before pivoting: the other columns would be repeated for each x (memory)
    pivot_longer(starts_with(curve), names_to = "x", names_prefix = curve, names_transform = list(x = as.integer), values_to = "y") |>
    summarise(y = mean(y, na.rm = TRUE), .by = c(all_of(keys), x)) |>
    mutate(x = x * scale)
  if (floor) {
    curves <- mutate(curves, y = y - min(y, na.rm = TRUE), .by = all_of(keys))
  }
  values <- data |>
    select(all_of(keys), channel, x = all_of(optimum)) |>
    filter(!is.na(x))
  chosen <- values |>
    summarise(x = median(x), .by = all_of(keys)) |>
    inner_join(nest(curves, .by = all_of(keys)), by = keys) |>
    mutate(y = map2_dbl(data, x, \(d, x) approx(d$x, d$y, xout = x)$y)) |>
    select(-data)
  list(curves = curves, values = values, chosen = chosen)
}

# The curves a parameter is chosen from (from get_curves()): one grey line per recording, their median
# (pink), and above, the distribution of the optimal values of the channels. The dashed line is the
# value fixed for all signals. The facets are given (e.g., facet_grid(reference ~ task))
plot_curves <- function(data, selected, facet, side = ggside::geom_xsidedensity) {
  data$curves |>
    ggplot(aes(x = x, y = y)) +
    geom_vline(xintercept = selected, linetype = "dashed", color = "grey20") +
    geom_line(aes(group = interaction(participant_id, acquisition)), alpha = 0.15, linewidth = 0.3) +
    geom_line(data = \(d) summarise(d, y = median(y, na.rm = TRUE), .by = !c(participant_id, acquisition, y)), color = "#E91E63", linewidth = 0.8) +
    side(data = data$values, aes(x = x, y = after_stat(density)), inherit.aes = FALSE, fill = "grey70", color = NA) +
    ggside::geom_xsidevline(xintercept = selected, linetype = "dashed", color = "grey20") +
    facet +
    ggside::scale_xsidey_continuous(breaks = NULL)
}

# Optimal values of the channels by window length (columns <parameter>_<length>s), by reference,
# pooled across recordings: half-violins, with their medians (points) and 50% and 90% intervals. The
# delays are multiples of a sample (or halfway between, as medians), so their density is smoothed more
# (adjust), and the dimensions are integers (histograms)
plot_lengths <- function(data, parameter, facet, ...) {
  lengths <- unlist(params$by_length$lengths)
  data |>
    select(task, reference, matches(paste0("^", parameter, "_\\d+s$"))) |>
    pivot_longer(-c(task, reference), names_to = "length", names_pattern = "_(\\d+)s$", names_transform = as.integer) |>
    filter(!is.na(value), length %in% lengths) |> # Not the 24- and 32-s estimates of the long tier (embedding_tiers())
    mutate(length = factor(length, levels = lengths)) |>
    ggplot(aes(x = length, y = value, color = reference, fill = reference)) +
    ggdist::stat_halfeye(
      ...,
      position = position_dodge(width = 0.9), .width = c(0.5, 0.9), scale = 0.7, normalize = "groups",
      slab_alpha = 0.4, point_size = 0.6, interval_size_range = c(0.3, 0.8)
    ) +
    facet +
    scale_color_material_d(aesthetics = c("color", "fill")) +
    labs(x = "Window length (s)", color = "Reference", fill = "Reference")
}

# Figure of the paper (Study 1): one column per parameter. Top: the curves it is chosen from, in the
# windows of the complexity indices (all channels), with one reference for legibility. Bottom: its
# optimal values by window length (channels of the analysis by length), with all references. `data`
# has one row per channel, with the reference labelled
plot_parameters <- function(data, shown_reference = "CSD") {
  ms <- 1000 / params$sfreq
  delay <- params$embedding$dimension_delay * ms
  shown <- filter(data, reference == shown_reference) |>
    mutate(Delay_ms = Embedding_Delay * ms)
  facet <- facet_wrap(~task, ncol = 1)
  # Smaller text and margins than the default, for 6 columns of panels on a page
  theme_figure <- theme_modern(axis.title.space = 5, axis.title.size = 9, axis.text.size = 7, legend.title.size = 9, legend.text.size = 8)
  curves <- function(...) plot_curves(..., facet = facet) + theme_figure + theme(ggside.panel.scale = 0.25)

  curve_delay <- curves(get_curves(shown, "QC_MI_tau", "Delay_ms", scale = ms), delay) +
    scale_x_log10(breaks = c(ms, 10, delay, 100)) +
    scale_y_log10() +
    labs(x = "Delay (ms)", y = "Mutual information")
  curve_dimension <- curves(get_curves(shown, "QC_FNN_m", "Dimension_Plateau", floor = TRUE), params$complexity$dimension, side = \(...) ggside::geom_xsidehistogram(..., binwidth = 0.5, center = 0)) +
    scale_x_continuous(breaks = seq_len(params$embedding$dimension_max)) + # Every dimension, so that the chosen one is labelled
    scale_y_continuous(labels = scales::label_percent()) +
    labs(x = "Dimension (m)", y = "False neighbours")
  curve_tolerance <- curves(get_curves(shown, "QC_ApEn_r", "Embedding_Tolerance", scale = 0.01), params$complexity$tolerance) +
    geom_vline(xintercept = 0.2, linetype = "dotted", color = "grey50") +
    scale_x_continuous(breaks = c(0.2, 0.6, 1)) +
    labs(x = "Tolerance (r, SD)", y = "Approximate entropy")

  by_length <- mutate(data, across(matches("^Delay_Fraser1986_\\d+s$"), \(x) x * ms))
  length_delay <- plot_lengths(by_length, "Delay_Fraser1986", facet, adjust = 3) +
    geom_hline(yintercept = delay, color = "grey20", linetype = "dashed") +
    scale_y_log10(breaks = c(10, delay, 100)) + # As in the curves, against the long tail
    labs(y = "Delay (ms)") +
    theme_figure
  length_dimension <- plot_lengths(by_length, "Dimension_Plateau", facet, density = "histogram", breaks = ggdist::breaks_fixed(width = 1), align = ggdist::align_center()) +
    labs(y = "Dimension (m)") +
    theme_figure
  length_tolerance <- plot_lengths(by_length, paste0("Tolerance_MaxApEn_m", params$complexity$dimension), facet) +
    labs(y = "Tolerance (SD)") +
    theme_figure

  patchwork::wrap_plots(curve_delay, curve_dimension, curve_tolerance, length_delay, length_dimension, length_tolerance, ncol = 3, guides = "collect") &
    theme(legend.position = "bottom")
}

# Study 2 (scalp locations; analysis/2_location.qmd). The Spearman correlations between channels across
# participants, for each condition, reference and index (`long`: participant_id, task, reference,
# channel, Index, value; both triangles of each matrix)
channel_correlations <- function(long, channels) {
  long |>
    nest(.by = c(task, reference, Index)) |>
    mutate(r = map(data, \(d) {
      pivot_wider(d, id_cols = participant_id, names_from = channel, values_from = value) |>
        select(all_of(channels)) |>
        cor(method = "spearman", use = "pairwise.complete.obs") |>
        as_tibble(rownames = "Channel1") |>
        pivot_longer(-Channel1, names_to = "Channel2", values_to = "rho")
    })) |>
    select(-data) |>
    unnest(r)
}

# The pairs of different channels, once each (channels ordered from front to back), with the regions of
# their channels: within a region, or frontal vs. posterior
channel_pairs <- function(correlations, channels, regions) {
  correlations |>
    filter(match(Channel1, channels) < match(Channel2, channels)) |>
    mutate(Comparison = case_when(
      regions[Channel1] == regions[Channel2] ~ paste("Within", tolower(regions[Channel1])),
      regions[Channel1] == "Frontal" & regions[Channel2] == "Posterior" ~ "Frontal vs. posterior", # Channel1 comes first
      .default = "Other"
    ))
}

# The median correlation of the pairs of channels within the frontal and within the posterior channels,
# and between a frontal and a posterior channel, by condition, reference and index
regional_medians <- function(pairs) {
  pairs |>
    filter(Comparison %in% c("Within frontal", "Within posterior", "Frontal vs. posterior")) |>
    summarise(rho = median(rho, na.rm = TRUE), .by = c(task, reference, Index, Comparison))
}

# The order of the indices within each group (`groups`: a named vector of each index's group, in the
# order of `group_levels`): hierarchical clustering (average linkage) of the Euclidean distances between
# their correlations between channels in all conditions and references (the level and the shape of the
# pattern), so that indices with the same pattern are next to each other
pattern_order <- function(pairs, groups, group_levels) {
  patterns <- pairs |>
    mutate(key = paste(task, reference, Channel1, Channel2)) |>
    select(Index, key, rho) |>
    pivot_wider(names_from = key, values_from = rho)
  map(group_levels, \(g) {
    x <- filter(patterns, groups[Index] == g)
    if (nrow(x) < 3) {
      return(x$Index)
    }
    x$Index[hclust(dist(as.matrix(select(x, -Index))), method = "average")$order]
  }) |>
    unlist()
}

# Figure of Study 2: the regional medians of each index (rows, in `order`, grouped by `groups`, a named
# vector of each index's group, in the order of `group_levels`), by reference (columns), in one condition
plot_regions <- function(regional, condition, order, groups, group_levels, text_size = 6) {
  regional |>
    filter(task == condition, Index %in% order) |>
    mutate(
      Index = factor(Index, levels = rev(order)),
      Group = factor(groups[as.character(Index)], levels = group_levels)
    ) |>
    ggplot(aes(x = rho, y = Index, color = Comparison)) +
    geom_vline(xintercept = 0, linewidth = 0.3, color = "grey60") +
    geom_point(size = 1.2) +
    facet_grid(Group ~ reference, scales = "free_y", space = "free_y") +
    scale_color_manual(values = c("Within frontal" = "#E69F00", "Within posterior" = "#56B4E9", "Frontal vs. posterior" = "#000000")) +
    scale_x_continuous(breaks = c(0, 0.5, 1)) +
    labs(x = "Median correlation between channels (ρ)", y = NULL, color = NULL) +
    theme_modern() +
    theme(
      axis.text.y = element_text(size = text_size), legend.position = "bottom",
      strip.text.y = element_text(angle = 0, hjust = 0), panel.spacing.x = unit(1, "lines")
    )
}

# Study 2, rule 7: the correlation between the frontal and the posterior values of each index across
# participants, disattenuated by their test-retest reliabilities (`rule`: region_rule() of tiers.R, with
# `task` and `reference` as labels), by condition (columns) and group (rows; indices in `order`), with each
# reference (colours). Values outside `limits` (from low reliabilities) are drawn at the limit, as crosses.
# Dashed: the threshold of the rule; dotted: `previous`, the threshold written beforehand (rules.md).
reference_colors <- c("CSD" = "#000000", "Average" = "#CC79A7", "Linked mastoids" = "#009E73")
plot_disattenuated <- function(rule, order, groups, group_levels, threshold = 0.50, previous = 0.80, limits = c(-0.6, 1.4), text_size = 6) {
  rule |>
    filter(Index %in% order, !is.na(disattenuated)) |> # Undefined when a reliability is not positive (in the text)
    mutate(
      Index = factor(Index, levels = rev(order)),
      Group = factor(groups[as.character(Index)], levels = group_levels),
      Outside = !is.na(disattenuated) & (disattenuated < limits[1] | disattenuated > limits[2]),
      disattenuated = pmin(pmax(disattenuated, limits[1]), limits[2])
    ) |>
    ggplot(aes(x = disattenuated, y = Index, color = reference, shape = Outside)) +
    geom_vline(xintercept = c(0, 1), linewidth = 0.3, color = "grey70") +
    geom_vline(xintercept = threshold, linewidth = 0.4, linetype = "dashed") +
    geom_vline(xintercept = previous, linewidth = 0.4, linetype = "dotted", color = "grey40") +
    geom_point(size = 1.2) +
    facet_grid(Group ~ task, scales = "free_y", space = "free_y") +
    scale_color_manual(values = reference_colors) +
    scale_shape_manual(values = c(`FALSE` = 16, `TRUE` = 4), guide = "none") +
    scale_x_continuous(limits = limits, breaks = c(0, 0.5, 1)) +
    labs(x = "Frontal vs. posterior values: disattenuated correlation (ρ)", y = NULL, color = NULL) +
    theme_modern() +
    theme(
      axis.text.y = element_text(size = text_size), legend.position = "bottom",
      strip.text.y = element_text(angle = 0, hjust = 0), panel.spacing.x = unit(1, "lines")
    )
}

# Study 2, rule 6: the three criteria for the references other than the CSD (`criteria`: reference_criteria()
# of tiers.R, with `reference` as labels), in the worse condition, by group (rows; indices in `order`).
# Hollow points fail the criterion (dashed: its threshold).
plot_references <- function(criteria, order, groups, group_levels, agreement = 0.80, reliability = 0.05, noise = 0.10, text_size = 6) {
  labels <- c(
    lower = "Agreement with the CSD\n(lower bound of ρ)",
    reliability_diff = "Test-retest reliability\nminus the CSD's",
    noise_diff = "Largest |ρ| with signal quality\nminus the CSD's"
  )
  thresholds <- tibble(Criterion = factor(labels, levels = labels), threshold = c(agreement, -reliability, noise))
  criteria |>
    filter(Index %in% order) |>
    mutate(pass_lower = !fails_agreement, pass_reliability_diff = !fails_reliability, pass_noise_diff = !fails_noise) |>
    pivot_longer(c(lower, reliability_diff, noise_diff), names_to = "Criterion") |>
    mutate(
      Pass = case_when(Criterion == "lower" ~ pass_lower, Criterion == "reliability_diff" ~ pass_reliability_diff, .default = pass_noise_diff),
      Criterion = factor(labels[Criterion], levels = labels),
      Index = factor(Index, levels = rev(order)),
      Group = factor(groups[as.character(Index)], levels = group_levels)
    ) |>
    ggplot(aes(x = value, y = Index, color = reference, shape = Pass)) +
    geom_vline(data = thresholds, aes(xintercept = threshold), linewidth = 0.4, linetype = "dashed") +
    geom_point(size = 1.2) +
    facet_grid(Group ~ Criterion, scales = "free", space = "free_y") +
    scale_color_manual(values = reference_colors) +
    scale_shape_manual(values = c(`TRUE` = 16, `FALSE` = 1), labels = c(`TRUE` = "Passes", `FALSE` = "Fails")) +
    labs(x = NULL, y = NULL, color = NULL, shape = NULL) +
    theme_modern() +
    theme(
      axis.text.y = element_text(size = text_size), legend.position = "bottom",
      strip.text.y = element_text(angle = 0, hjust = 0), panel.spacing.x = unit(1, "lines")
    )
}
