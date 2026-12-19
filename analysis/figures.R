# Figures shared by the reports (analysis/1_parameters.qmd, analysis/2_location.qmd, analysis/4_replication.qmd) and the paper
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
# (adjust), and the dimensions are integers (histograms). With `tiers` (tier_parameters() of tiers.R, with
# Tier), the lengths of the tiers are shaded and named on the axis; `log` for a log scale of the values,
# where the shading cannot start at -Inf
plot_lengths <- function(data, parameter, facet, ..., tiers = NULL, log = FALSE) {
  lengths <- unlist(params$by_length$lengths)
  p <- data |>
    select(task, reference, matches(paste0("^", parameter, "_\\d+s$"))) |>
    pivot_longer(-c(task, reference), names_to = "length", names_pattern = "_(\\d+)s$", names_transform = as.integer) |>
    filter(!is.na(value), length %in% lengths) |> # Not the 24- and 32-s estimates of the long tier (embedding_tiers())
    mutate(length = factor(length, levels = lengths)) |>
    ggplot(aes(x = length, y = value, color = reference, fill = reference))
  if (!is.null(tiers)) {
    tiers <- mutate(tiers, position = match(Length, lengths), Tier = tolower(as.character(Tier)))
    p <- p +
      scale_x_discrete(labels = \(x) if_else(x %in% tiers$Length, paste0(x, "\n", tiers$Tier[match(x, tiers$Length)]), x)) + # Discrete before the shading, placed by position
      geom_rect(data = tiers, aes(xmin = position - 0.48, xmax = position + 0.48, ymin = if (log) 0 else -Inf, ymax = Inf), inherit.aes = FALSE, fill = "grey92", color = NA)
  }
  p +
    ggdist::stat_halfeye(
      ...,
      position = position_dodge(width = 0.9), .width = c(0.5, 0.9), scale = 0.7, normalize = "groups",
      slab_alpha = 0.4, point_size = 0.6, interval_size_range = c(0.3, 0.8)
    ) +
    facet +
    scale_color_material_d(aesthetics = c("color", "fill")) +
    labs(x = "Window length (s)", color = "Reference", fill = "Reference")
}

# The value chosen at the length of each tier (column `column` of `tiers`, from tier_parameters()): a black
# line across its half-violins
tier_marks <- function(tiers, column) {
  marks <- mutate(tiers, position = match(Length, unlist(params$by_length$lengths)), y = .data[[column]])
  geom_segment(data = marks, aes(x = position - 0.45, xend = position + 0.45, y = y, yend = y), inherit.aes = FALSE, linewidth = 0.6, color = "black")
}

# Figure of the paper (Study 1): one column per parameter. Top: the curves it is chosen from, in the
# windows of the complexity indices (all channels), with one reference for legibility. Bottom: its
# optimal values by window length (channels of the analysis by length), with all references, and, with
# `tiers` (tier_parameters() of tiers.R, with Tier), the lengths of the tiers shaded, with the dimension
# chosen there. `data` has one row per channel, with the reference labelled
plot_parameters <- function(data, shown_reference = "CSD", tiers = NULL) {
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
  length_delay <- plot_lengths(by_length, "Delay_Fraser1986", facet, adjust = 3, tiers = tiers, log = TRUE) +
    geom_hline(yintercept = delay, color = "grey20", linetype = "dashed") +
    scale_y_log10(breaks = c(10, delay, 100)) + # As in the curves, against the long tail
    labs(y = "Delay (ms)") +
    theme_figure
  length_dimension <- plot_lengths(by_length, "Dimension_Plateau", facet, density = "histogram", breaks = ggdist::breaks_fixed(width = 1), align = ggdist::align_center(), tiers = tiers) +
    labs(y = "Dimension (m)") +
    theme_figure
  # The tolerance of the chosen dimension at all lengths, without the tolerance of each tier: the long tier's
  # is that of m = 5, which would be off these half-violins
  length_tolerance <- plot_lengths(by_length, paste0("Tolerance_MaxApEn_m", params$complexity$dimension), facet, tiers = tiers) +
    labs(y = "Tolerance (SD)") +
    theme_figure
  if (!is.null(tiers)) { # The dimension of each tier
    length_dimension <- length_dimension + tier_marks(tiers, "m")
  }

  patchwork::wrap_plots(curve_delay, curve_dimension, curve_tolerance, length_delay, length_dimension, length_tolerance, ncol = 3, guides = "collect") &
    theme(legend.position = "bottom")
}

# Figure of the paper (Study 1, window length and tiers), a coloured table of the indices: one row per index,
# grouped by tier (its window, dimension and tolerance on the left), from the fastest to the slowest to
# converge. Its columns: the convergence at each length (`convergence`, from convergence_rule() of tiers.R: the
# lower bound of the bootstrap interval of the correlation with the longest windows, worst reference), with the
# length of the tier outlined; the reliability at the length of the tier (`reliability`: Index, length, Type,
# "Split-half" or "Test–retest", and r); and the change of the value from the shortest to the longest windows
# (`change`: Index and change, NA when it is not interpreted, shown as "–"). `tiers` from tier_rule(), `settings`
# from tier_parameters() with Tier. The values are printed, so the colours only guide the eye: convergence in
# four bins (one hue, green; 0.90 is the threshold of the rule), reliability in a lighter hue, change in two
# hues around grey (capped at ±100%)
plot_tiers <- function(convergence, tiers, settings, reliability, change, text_size = 1.75, label_size = 5.2) {
  lengths <- unlist(params$by_length$lengths)
  index_levels <- convergence |> # Within each tier, from the fastest to the slowest to converge (top to bottom)
    summarise(mean_lower = mean(lower, na.rm = TRUE), .by = Index) |>
    inner_join(tiers, by = "Index") |>
    arrange(Tier, converged, desc(mean_lower)) |>
    pull(Index)
  nice <- \(x) str_replace(x, "^RQAE_", "RQA_") |> str_replace_all("_", " ")
  strips <- settings |>
    left_join(count(tiers, Tier), by = "Tier") |>
    arrange(Tier) |>
    mutate(Strip = sprintf("**%s**<br>%g-s windows<br>*m* = %d<br>*r* = %.2f SD", Tier, Length, m, Tolerance))
  blocks <- c(
    Convergence = paste0("Convergence by window length\nagainst the ", max(lengths), "-s window"),
    Reliability = "Reliability\n(at the tier's length)",
    Change = "Change\nof value"
  )
  length_column <- \(L) paste(L, "s")
  columns <- c(length_column(lengths[lengths < max(lengths)]), "Split-half", "Test–retest", paste0(min(lengths), "–", max(lengths), " s"))
  r_text <- \(x) if_else(is.na(x), "", sub("^(-?)0\\.", "\\1.", sprintf("%.2f", x))) # APA: no leading zero
  bins <- c("< 0.80" = "#F2F5F1", "0.80–0.90" = "#CFE6CC", "0.90–0.95" = "#5FA35C", "≥ 0.95" = "#2E7D32")
  reliability_colors <- colorRampPalette(c("#FBF7EE", "#E9D7AE", "#C9A55A"))(101) # From 0.40 (or less) to 1
  change_colors <- colorRampPalette(c("#B2591B", "#E7B98F", "#EDEDED", "#9FB6D9", "#3D5FA8"))(101) # Decrease, none, increase

  cells <- bind_rows(
    convergence |>
      mutate(
        Block = blocks[["Convergence"]], Column = length_column(length),
        fill = coalesce(bins[as.character(cut(lower, c(-Inf, 0.80, 0.90, 0.95, Inf), labels = names(bins), right = FALSE))], "white"),
        text = r_text(lower), dark = coalesce(lower >= 0.90, FALSE)
      ),
    reliability |>
      inner_join(select(tiers, Index, length = Length), by = c("Index", "length")) |>
      mutate(
        Block = blocks[["Reliability"]], Column = Type,
        fill = reliability_colors[round(100 * pmin(pmax((r - 0.4) / 0.6, 0), 1)) + 1], text = r_text(r), dark = FALSE
      ),
    change |>
      mutate(
        Block = blocks[["Change"]], Column = last(columns),
        fill = if_else(is.na(change), "white", change_colors[round(50 * pmin(pmax(change, -1), 1)) + 51]),
        text = case_when(is.na(change) ~ "–", round(100 * change) == 0 ~ "0%", .default = sprintf("%+.0f%%", 100 * change)),
        dark = coalesce(abs(change) >= 0.6, FALSE)
      )
  ) |>
    select(Index, Block, Column, fill, text, dark) |>
    inner_join(select(tiers, Index, Tier), by = "Index") |>
    left_join(select(strips, Tier, Strip), by = "Tier") |>
    mutate(
      Index = factor(Index, levels = rev(index_levels)),
      Column = factor(Column, levels = columns),
      Block = factor(Block, levels = blocks),
      Strip = factor(Strip, levels = strips$Strip)
    )
  # The length of each tier, outlined (none for the long tier, computed at the length of the reference)
  outline <- strips |>
    filter(length_column(Length) %in% columns) |>
    transmute(Strip = factor(Strip, levels = strips$Strip), Block = factor(blocks[["Convergence"]], levels = blocks), x = match(length_column(Length), columns), ymax = n + 0.5)

  ggplot(cells, aes(x = Column, y = Index)) +
    geom_tile(aes(fill = fill), color = "white", linewidth = 0.4) +
    geom_text(aes(label = text, color = dark), size = text_size) +
    geom_rect(data = outline, aes(xmin = x - 0.5, xmax = x + 0.5, ymin = 0.5, ymax = ymax), inherit.aes = FALSE, fill = NA, color = "black", linewidth = 0.5) +
    facet_grid(Strip ~ Block, scales = "free", space = "free", switch = "y") +
    scale_fill_identity(guide = "legend", breaks = unname(bins), labels = names(bins), name = "Convergence (lower bound of ρ)") +
    scale_color_manual(values = c(`TRUE` = "white", `FALSE` = "grey15"), guide = "none") +
    scale_x_discrete(position = "top", expand = c(0, 0)) +
    scale_y_discrete(labels = nice, expand = c(0, 0)) +
    labs(x = NULL, y = NULL) +
    theme_minimal(base_size = 7) +
    theme(
      panel.grid = element_blank(),
      axis.text.y.left = element_text(size = label_size, color = "grey10"),
      axis.text.x.top = element_text(size = 6, color = "grey10"),
      strip.text.x = element_text(size = 7, face = "bold", margin = margin(b = 3)),
      strip.text.y.left = ggtext::element_markdown(angle = 0, size = 6.3, hjust = 0, lineheight = 1.25),
      strip.placement = "outside",
      panel.spacing.x = unit(4, "pt"),
      panel.spacing.y = unit(5, "pt"),
      plot.margin = margin(2, 2, 2, 2),
      legend.position = "bottom",
      legend.margin = margin(0, 0, 0, 0),
      legend.key.size = unit(7, "pt"),
      legend.text = element_text(size = 6),
      legend.title = element_text(size = 6.5)
    )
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

# Study 2: the correlation across participants (recordings before the battery) of each channel of an index with
# the mean of a region (`long`: participant_id, task, acquisition, reference, channel, Index, value; `by_region`:
# the means of each region, as for rule 7), by condition and reference
seed_correlations <- function(long, by_region, region = "Posterior") {
  seed <- by_region |>
    filter(acquisition == "pre", Region == region) |>
    select(participant_id, task, reference, Index, seed = value)
  long |>
    filter(acquisition == "pre") |>
    inner_join(seed, by = c("participant_id", "task", "reference", "Index")) |>
    summarise(r = cor(value, seed, method = "spearman", use = "complete.obs"), .by = c(task, reference, Index, channel))
}

# Figure of the paper (Study 2), in one condition. (a) Scalp maps of a few exemplar indices by reference: the
# correlation of each channel with the posterior mean (`seeds`, from seed_correlations(); `exemplars`: a named
# vector of the pattern of each, e.g., c(PFD = "uniform")). (b) Rule 7 for every index, by reference (`rule7`:
# region_rule() of tiers.R). (c) The correlations between channels with the CSD of every index (`correlations`: channel_correlations()), by tier (`tiers`: tier_rule()),
# from the most to the least uniform (rule 7), the channels from front to back (`electrodes`: channel, x, y, from
# electrodes.csv). The references are codes (average, mastoids, csd), labelled by `references`. The colours of the
# correlations are those of the other figures of the paper (blue negative, red positive)
plot_location <- function(seeds, rule7, correlations, tiers, electrodes, exemplars, condition, references,
                          threshold = 0.50, n_col = 18, labelled = c("RotAsym", "MSEn", "PermEn", "SampEn", "LZC", "DFA", "HFD"),
                          rightmost = 3) {
  exemplar_labels <- set_names(paste0(names(exemplars), ": ", exemplars), names(exemplars))
  exemplar_colors <- set_names(c("#009E73", "#E69F00", "#CC79A7", "#56B4E9")[seq_along(exemplars)], names(exemplars))
  diverging <- c("#2B5C8A", "#9FBAD3", "#F2F2F2", "#E3A08C", "#B2402B")
  scale_rho <- scale_fill_gradientn(colors = diverging, limits = c(-1, 1), breaks = c(-1, -0.5, 0, 0.5, 1), oob = scales::squish, name = "ρ across participants", na.value = "grey30")
  title_theme <- theme(plot.title = element_text(size = 7.5, face = "bold"), plot.subtitle = element_text(size = 6.5, color = "grey30", margin = margin(b = 3)))
  theme_panel <- theme_classic(base_size = 7) +
    title_theme +
    theme(legend.position = "bottom", legend.text = element_text(size = 6), legend.title = element_text(size = 6.5), legend.key.size = unit(6, "pt"))
  label_reference <- \(x) factor(references[x], levels = references)
  short_name <- \(x) x |>
    str_replace("^RQAE_", "RQA ") |>
    str_replace("^MFDFA_", "MF ") |>
    str_replace_all(c(TrappingTime = "TT", Laminarity = "Lam", Determinism = "Det", Divergence = "Div", DiagRec = "DRec", Fluctuation = "Fluct", Increment = "Incr", Asymmetry = "Asym", HjorthMobility = "HjorthMob"))

  # (a) The scalp maps: the head (radius 1.12, as the outer channels lie slightly beyond the circle of radius 1)
  head <- tibble(t = seq(0, 2 * pi, length.out = 200), x = 1.12 * cos(t), y = 1.12 * sin(t))
  nose <- tibble(x = c(-0.12, 0, 0.12), y = c(1.11, 1.24, 1.11))
  ears <- bind_rows(
    tibble(t = seq(pi / 2, 3 * pi / 2, length.out = 40), x = -1.12 + 0.07 * cos(t), y = 0.2 * sin(t), side = "left"),
    tibble(t = seq(-pi / 2, pi / 2, length.out = 40), x = 1.12 + 0.07 * cos(t), y = 0.2 * sin(t), side = "right")
  )
  maps <- seeds |>
    filter(task == condition, Index %in% names(exemplars)) |>
    inner_join(electrodes, by = "channel") |>
    mutate(Index = factor(exemplar_labels[Index], levels = exemplar_labels), reference = label_reference(reference), seed = channel_region(channel) == "Posterior")
  p_maps <- ggplot(maps, aes(x, y)) +
    geom_polygon(data = head, fill = "white", color = "grey40", linewidth = 0.3) +
    geom_path(data = nose, color = "grey40", linewidth = 0.3) +
    geom_path(data = ears, aes(group = side), color = "grey40", linewidth = 0.3) +
    geom_point(aes(fill = r, color = seed, stroke = if_else(seed, 0.45, 0.1)), shape = 21, size = 1.75) +
    facet_grid(Index ~ reference, switch = "y") +
    scale_rho +
    scale_color_manual(values = c(`TRUE` = "black", `FALSE` = "grey60"), guide = "none") +
    coord_equal(clip = "off") +
    labs(title = "A. Three patterns across the scalp", subtitle = "Each channel's ρ with the posterior mean (outlined)") +
    theme_void(base_size = 7) +
    title_theme +
    theme(
      strip.text.x = element_text(face = "bold", size = 6.5, margin = margin(b = 2)),
      strip.text.y.left = element_text(face = "bold", size = 6.5, angle = 90, margin = margin(r = 2)),
      legend.position = "none", panel.spacing = unit(3, "pt")
    )

  # (b) Rule 7 by reference: values beyond the axis (from low reliabilities) are drawn at its limits
  limits <- c(-0.6, 1.4)
  dots <- rule7 |>
    filter(task == condition, !is.na(disattenuated)) |>
    mutate(reference = factor(references[reference], levels = rev(references)), x = pmin(pmax(disattenuated, limits[1]), limits[2]))
  # Named: the exemplars and `labelled` with the CSD, those of them below the threshold with the other
  # references, and the `rightmost` largest values of each reference (with their value when drawn at a limit);
  # alternately above and below their row, from left to right, so that neighbours do not collide
  named <- dots |>
    filter(
      Index %in% c(names(exemplars), labelled) & (reference == references[["csd"]] | disattenuated < threshold) |
        rank(-disattenuated, ties.method = "first") <= rightmost,
      .by = reference
    ) |>
    arrange(reference, x) |>
    mutate(
      y = as.numeric(reference), nudge = if_else(row_number() %% 2 == 1, 0.3, -0.3),
      label = if_else(x != disattenuated, sprintf("%s (%.1f)", Index, disattenuated), Index),
      .by = reference
    )
  p_rule7 <- ggplot(dots, aes(x, reference)) +
    scale_y_discrete() + # Discrete before the shading
    annotate("rect", xmin = -Inf, xmax = threshold, ymin = -Inf, ymax = Inf, fill = "grey94") +
    geom_vline(xintercept = threshold, linetype = "dashed", linewidth = 0.3) +
    ggdist::stat_dots(side = "both", binwidth = 0.022, color = "grey60", fill = "grey60", overflow = "compress") +
    geom_point(data = \(x) filter(x, Index %in% names(exemplars)), aes(color = Index), size = 1.8) +
    ggrepel::geom_text_repel(
      data = named, aes(x = x, y = y, label = label, color = Index), nudge_y = named$nudge, direction = "x", size = 1.9,
      segment.size = 0.2, segment.color = "grey55", min.segment.length = 0, box.padding = 0.1, seed = 1
    ) +
    scale_color_manual(values = exemplar_colors, na.value = "grey20", guide = "none") +
    scale_x_continuous(limits = limits, breaks = c(-0.5, 0, 0.5, 1)) +
    labs(x = "Frontal vs. posterior means (disattenuated ρ)", y = NULL, title = "B. The reference decides whether the scalp is uniform", subtitle = "Each dot is an index") +
    theme_panel

  # (c) The matrices with the CSD, by tier: every tier starts a row of its own (empty panels complete the rows)
  channel_order <- electrodes |>
    filter(channel %in% correlations$Channel1) |>
    arrange(desc(y)) |> # By the front-back position alone: row by row, the outer channels would make periodic stripes
    pull(channel)
  index_order <- rule7 |>
    filter(reference == "csd", task == condition) |>
    inner_join(select(tiers, Index, Tier), by = "Index") |>
    arrange(Tier, desc(disattenuated)) |>
    select(Index, Tier)
  slots <- index_order |>
    mutate(Index = short_name(Index)) |>
    group_split(Tier) |>
    map(\(t) bind_rows(t, tibble(Index = strrep(" ", seq_len((-nrow(t)) %% n_col) + 100 * as.integer(t$Tier[1])), Tier = t$Tier[1]))) |>
    list_rbind() |>
    mutate(row = (row_number() - 1) %/% n_col + 1)
  mosaic <- correlations |>
    filter(task == condition, reference == "csd") |>
    inner_join(index_order, by = "Index") |>
    mutate(
      Channel1 = factor(Channel1, levels = channel_order), Channel2 = factor(Channel2, levels = rev(channel_order)),
      Index = factor(short_name(Index), levels = slots$Index), rho = if_else(Channel1 == Channel2, NA, rho)
    )
  p_matrices <- ggplot(mosaic, aes(Channel1, Channel2, fill = rho)) +
    geom_raster() +
    facet_wrap(~Index, ncol = n_col, drop = FALSE) +
    scale_rho +
    scale_x_discrete(breaks = NULL) +
    scale_y_discrete(breaks = NULL) +
    coord_equal() +
    labs(x = NULL, y = NULL, title = "C. Correlations between channels with the CSD, every index by tier",
      subtitle = "Channels from front to back; in each tier, from the most to the least uniform (B)") +
    theme_void(base_size = 7) +
    title_theme +
    theme(
      strip.text = element_text(size = 4.3, margin = margin(b = 0.5)), panel.spacing = unit(1.5, "pt"),
      legend.position = "bottom", legend.key.height = unit(5, "pt"), legend.key.width = unit(22, "pt"),
      legend.text = element_text(size = 6), legend.title = element_text(size = 6.5)
    )

  top <- p_maps + p_rule7 + patchwork::plot_layout(widths = c(1.1, 1))
  patchwork::wrap_elements(top) / patchwork::wrap_elements(full = tier_grob(p_matrices, slots)) + patchwork::plot_layout(heights = c(1.15, 1))
}

# A faceted plot whose rows of panels are grouped by tier (`slots`: Index, Tier, and row, the row of panels of
# each slot, the tiers in order), as a table of grobs, with each tier named on its left and a grey line between
# two tiers. They are drawn into the table rather than in a plot beside it, so that they fall exactly on the rows
tier_grob <- function(p, slots, gap = unit(6, "pt"), label_width = unit(10, "pt")) {
  g <- ggplotGrob(p)
  rows_of <- \(pattern) sort(unique(g$layout$t[grepl(pattern, g$layout$name)])) # The table rows of the strips or panels, by row of panels
  tiers <- summarise(slots, first = min(row), last = max(row), .by = Tier)
  for (k in rev(tiers$first[-1])) { # A row for each line, above the strips of the first row of a tier (from the bottom up)
    g <- gtable::gtable_add_rows(g, gap, pos = rows_of("^strip-t")[k] - 1)
  }
  panels <- g$layout[grepl("^panel", g$layout$name), ]
  strip_t <- rows_of("^strip-t")
  panel_t <- rows_of("^panel")
  for (k in tiers$first[-1]) {
    line <- grid::segmentsGrob(y0 = 0.5, y1 = 0.5, gp = grid::gpar(col = "grey60", lwd = 0.6))
    g <- gtable::gtable_add_grob(g, line, t = strip_t[k] - 1, l = min(panels$l), r = max(panels$r), name = paste0("tier-line-", k))
  }
  g <- gtable::gtable_add_cols(g, label_width, pos = 0)
  for (i in seq_len(nrow(tiers))) {
    label <- grid::textGrob(as.character(tiers$Tier[i]), rot = 90, gp = grid::gpar(fontsize = 6.5, fontface = "bold"))
    g <- gtable::gtable_add_grob(g, label, t = strip_t[tiers$first[i]], b = panel_t[tiers$last[i]], l = 1, name = paste0("tier-label-", i))
  }
  g
}

# The recommendations (the paper's General Discussion, also in analysis/4_replication.qmd) ---------------------------

# The recommendations as a pipeline, in four stages: (1) the recommended indices of Study 3, in the lane of the tier
# they are computed in; (2) a drawing of the embedding (a vector of the signal and a neighbour, with the tolerance
# around the vector's points, then the path of the signal in the embedding space), and, in each lane, a signal cut
# into the windows of the tier, with its parameters (Study 1); (3) the reference and the channels (Study 2); (4) what
# to report. A diagram drawn in a canvas of 140 x 110 units of 0.05 in, so for a figure of 7 x 5.5 in (the widths of
# the chips are measured in it). Arguments: tier_info, the tiers of params.json (tier_indices); recommended and
# dimensions, those of Study 3 (structure.rds: recommended, higher); n_regional, the number of regional indices with
# the CSD (rule 7); delay and sfreq, the delay (in samples) and the sampling rate; electrodes, the positions of the
# channels (analysis/electrodes.csv); colors, those of the higher-order dimensions in Figure 4 (3_structure.qmd);
# embedding_length, the length of the windows in which the embedding parameters (indices of Study 3) are estimated
plot_recommendations <- function(tier_info, recommended, dimensions, n_regional, delay, sfreq, electrodes,
                                 colors = c("Fast-activity diversity" = "#2196F3", Arrhythmicity = "#9C27B0", Smoothness = "#FF9800"),
                                 embedding_length = 8) {
  ink <- "#16213A" # The dark elements: the numbers, the signals' screens, the report
  ink_soft <- "#2B3B5E"
  panel_fill <- "#EDF0F4"
  muted <- "#7B8794"
  flow <- "#A7B0BD"
  ok <- "#1E8E4A"
  ok_light <- "#6BE39A"
  time_colors <- c("#22D3EE", "#FDE68A") # Along the signal of the embedding drawing, from its start to its end
  vector_color <- "#FF5C8A"
  trace_color <- "#DCE6F8"
  warn <- "#E53935"
  region_fills <- c(Frontal = "#3A7D8C", Posterior = "#B5651D", Central = "#C3C9D1")
  stopifnot(setequal(dimensions$Label, names(colors)))
  dimension_colors <- set_names(colors[dimensions$Label], dimensions$dimension)

  # The tiers, and the tier of each recommended index (the embedding parameters: that of their windows)
  tiers <- tibble(
    tier = names(tier_info), Tier = str_to_title(tier), length = map_dbl(tier_info, "length"), m = map_dbl(tier_info, "dimension"),
    r = map_dbl(tier_info, "tolerance"), w = map_dbl(tier_info, \(t) t$fuzzy_width %||% NA_real_), n = map_int(tier_info, \(t) length(t$indices))
  ) |>
    arrange(length)
  base <- \(x) sub("_(Frontal|Posterior)$", "", sub("^[A-Za-z]+_", "", x)) # "Entropy_CPEn_Posterior" -> "CPEn"
  tier_of <- \(index) map_chr(index, \(i) {
    if (startsWith(i, "Embedding_")) return(tiers$tier[tiers$length == embedding_length])
    tiers$tier[map_lgl(tier_info[tiers$tier], \(t) base(i) %in% unlist(t$indices))]
  })
  rec <- recommended |>
    mutate(
      tier = tier_of(index), color = dimension_colors[as.character(dimension)],
      label = Index |> str_replace(" \\(posterior\\)", "<sub>post</sub>") |> str_replace(" \\(frontal\\)", "<sub>front</sub>")
    )

  # The lanes of the tiers, shared by stages 1 (their indices) and 2 (their windows and parameters)
  lanes <- tiers |> mutate(ymin = c(57.5, 39, 20.5), ymax = ymin + 16, y = (ymin + ymax) / 2)
  top <- 110
  p <- ggplot() +
    rec_stage(0, 37, 17, top, 1, "Choose indices", panel_fill, ink) +
    rec_stage(40.5, 91, 17, top, 2, "Set windows & embedding", panel_fill, ink) +
    rec_stage(94.5, 140, 17, top, 3, "Set reference & channels", panel_fill, ink)

  # (1) The indices: a key (the minimal set filled; with the others, the full map; colour: the higher-order dimension),
  # then the chips of each tier, in its lane
  key <- rec_chips(c(sprintf("Minimal set · %s", sum(rec$minimal)), sprintf("Full map · %s", nrow(rec))), 3.2, 95.3,
                   bold = c(TRUE, FALSE), fill = c(muted, "white"), colour = muted, text = c("white", ink), r = 5)
  legend <- tibble(x = 4.2, y = 90 - 2.9 * (seq_len(nrow(dimensions)) - 1), label = dimensions$Label, colour = unname(dimension_colors))
  p <- p + key$layers +
    geom_point(data = legend, aes(x, y, colour = I(colour)), size = 1.7) +
    rec_text(legend$x + 2, legend$y, legend$label, 6, hjust = 0, colour = ink)
  for (i in seq_len(nrow(lanes))) {
    r <- rec |>
      filter(tier == lanes$tier[i]) |>
      arrange(!minimal, dimension)
    chips <- rec_chips(r$label, 3.2, lanes$y[i], width = 30.8, bold = r$minimal, fill = if_else(r$minimal, r$color, "white"),
                       colour = r$color, text = if_else(r$minimal, "white", ink), h = 2.9, row_gap = 0.75)
    p <- p + rec_box(1.8, 35.2, lanes$ymin[i], lanes$ymax[i], fill = "white", colour = NA, r = 4) + chips$layers +
      rec_chevron(38.75, lanes$y[i], flow, s = 1.5)
  }

  # (2) The embedding, on a screen, drawn with a chaotic oscillator (rec_oscillator()), whose path in the embedding
  # space is a classical attractor: a segment of the signal with one vector (m points, a delay apart), the tolerance
  # around each of its points, and a neighbour (each point within r of the vector's), the segment being chosen so
  # that it is one as drawn; then the embedding space (its first two coordinates): the path of the signal (grey), that
  # of the segment (in the colours of its time), and the two vectors as points, the neighbour within r
  delay_ms <- delay * 1000 / sfreq
  r_short <- tiers$r[1]
  n <- 100 # The samples of the segment
  long <- 1500 # The samples of the path in the embedding space, from the start of the segment
  from <- 14 # The first sample of the vector
  starts <- (from + 4 * delay + 4):(n - 3 * delay)
  oscillator <- rec_oscillator(long + delay + 600, sfreq)$x
  for (offset in 0:600) {
    signal <- oscillator[offset + seq_len(long + delay)]
    first <- signal[from + delay * 0:3]
    gaps <- map_dbl(starts, \(k) max(abs(signal[k + delay * 0:3] - first)))
    near <- gaps > 0.35 * r_short & gaps < 0.7 * r_short # A neighbour, and not the same vector
    # A vector whose labels have room, and whose tolerance is inside the oscillator's range
    inside <- all(abs(first[1:2]) + r_short < 0.95 * max(abs(range(oscillator))))
    if (any(near) && diff(range(first)) > 1.2 && min(first) > -1.4 && inside) break
  }
  stopifnot(any(near), offset < 600)
  start <- starts[near][which.min(abs(gaps[near] - 0.5 * r_short))]
  second <- signal[start + delay * 0:3]
  y_scale <- 2.5
  baseline <- 82.6
  to_x <- \(i) 45 + (i - 1) * 20 / (n - 1)
  to_y <- \(x) 91.3 + x * y_scale
  smooth <- \(i, k = 6) spline(seq_along(i), signal[i], n = k * length(i))$y # The signal at samples i, interpolated
  time <- colorRampPalette(time_colors)(6 * n)
  trace <- tibble(X = to_x(seq(1, n, length.out = 6 * n)), Y = to_y(smooth(seq_len(n))), colour = time)
  v1 <- tibble(X = to_x(from + delay * 0:3), Y = to_y(first))
  v2 <- tibble(X = to_x(start + delay * 0:3), Y = to_y(second), ymin = v1$Y - r_short * y_scale, ymax = v1$Y + r_short * y_scale)
  # The embedding space, 7.9 units around its centre
  cx <- 79.4
  cy <- 88.8
  cloud <- tibble(a = smooth(seq_len(long)), b = smooth(delay + seq_len(long)))
  centre <- c(mean(range(cloud$a)), mean(range(cloud$b)))
  s <- 2 * 7.9 / max(diff(range(cloud$a)), diff(range(cloud$b)))
  cloud <- mutate(cloud, X = cx + (a - centre[1]) * s, Y = cy + (b - centre[2]) * s)
  space <- mutate(cloud[seq_len(6 * n), ], colour = time)
  A <- c(cx + (first[1] - centre[1]) * s, cy + (first[2] - centre[2]) * s)
  B <- c(cx + (second[1] - centre[1]) * s, cy + (second[2] - centre[2]) * s)
  p <- p +
    rec_box(42.3, 89.2, 77, 100.5, fill = ink, colour = NA, r = 4) +
    geom_path(data = trace, aes(X, Y, colour = I(colour), group = 1), linewidth = 0.45, lineend = "round") +
    geom_segment(data = v1, aes(x = X, xend = X, y = baseline, yend = Y), linetype = "11", colour = vector_color, linewidth = 0.3) +
    geom_errorbar(data = v2, aes(x = X, ymin = ymin, ymax = ymax), width = 0.9, colour = vector_color, linewidth = 0.3, alpha = 0.85) +
    geom_point(data = v1, aes(X, Y), colour = vector_color, size = 1.4) +
    geom_point(data = v2, aes(X, Y), colour = vector_color, size = 1.25, shape = 21, fill = ink, stroke = 0.55) +
    annotate("segment", x = v1$X[1], xend = v1$X[2], y = baseline, yend = baseline, linewidth = 0.3, colour = "white",
             arrow = arrow(ends = "both", length = unit(1.7, "pt"), angle = 25, type = "closed")) +
    rec_text(v1$X[1] - 0.4, baseline - 2.2, sprintf("τ = %s ms", delay_ms), 6, hjust = 0, colour = "white") +
    rec_text(v1$X[4] + 1, baseline + 0.3, "*m* points", 6, hjust = 0, colour = vector_color) +
    rec_text(v2$X[which.min(v2$ymin)], min(v2$ymin) - 1.2, "± *r*", 6, colour = vector_color) +
    annotate("segment", x = 66.4, xend = 68.3, y = cy, yend = cy, colour = flow, linewidth = 0.35, arrow = arrow(length = unit(2.5, "pt"), type = "closed", angle = 25)) +
    annotate("path", x = c(cx - 8.6, cx - 8.6, cx + 8.6), y = c(cy + 8.6, cy - 8.6, cy - 8.6), colour = flow, linewidth = 0.25, alpha = 0.6) +
    geom_path(data = cloud, aes(X, Y), colour = trace_color, linewidth = 0.13, alpha = 0.45, lineend = "round") +
    geom_path(data = space, aes(X, Y, colour = I(colour), group = 1), linewidth = 0.45, lineend = "round") +
    rec_box(A[1] - r_short * s, A[1] + r_short * s, A[2] - r_short * s, A[2] + r_short * s, fill = alpha(vector_color, 0.25), colour = vector_color, r = 1.2, linewidth = 0.4) +
    annotate("point", x = A[1], y = A[2], colour = vector_color, size = 1.4) +
    annotate("point", x = B[1], y = B[2], colour = vector_color, size = 1.25, shape = 21, fill = ink, stroke = 0.55) +
    rec_text(A[1] - r_short * s - 0.5, A[2] + r_short * s - 0.2, "*r*", 6.5, hjust = 1, vjust = 1, colour = vector_color, fill = alpha(ink, 0.8)) +
    rec_text(cx + 8.6, cy - 9.8, "x(*t*)", 5, hjust = 1, colour = flow) +
    rec_text(cx - 9.7, cy + 8.6, "x(*t* + τ)", 5, hjust = 1, colour = flow, angle = 90)

  # The lanes: each with a signal cut into its windows, and its parameters
  eeg <- rec_eeg(16, 125, 3)
  x0 <- 57.5
  x1 <- 77
  gap <- 0.4
  for (i in seq_len(nrow(lanes))) {
    lane <- lanes[i, ]
    k <- 16 / lane$length
    half <- 4.7
    tile <- (x1 - x0 - (k - 1) * gap) / k
    p <- p + rec_box(42.3, 89.2, lane$ymin, lane$ymax, fill = "white", colour = NA, r = 4)
    trace <- mutate(eeg, X = x0 + (t - min(t)) * (x1 - x0) / 16, Y = lane$y + pmax(pmin(x, 2.6), -2.6) * (half - 0.7) / 2.6, tile = NA_integer_)
    for (j in seq_len(k)) {
      xmin <- x0 + (j - 1) * (tile + gap)
      p <- p + rec_box(xmin, xmin + tile, lane$y - half, lane$y + half, fill = ink, colour = NA, r = 2)
      trace$tile[trace$X > xmin + 0.15 & trace$X < xmin + tile - 0.15] <- j
    }
    width <- if (is.na(lane$w)) "" else sprintf("<br>*w* = **%s**", lane$w)
    p <- p +
      geom_path(data = filter(trace, !is.na(tile)), aes(X, Y, group = tile), linewidth = 0.13, colour = trace_color) +
      rec_text(44.5, lane$y + 4.5, toupper(lane$Tier), 5, hjust = 0, colour = muted) +
      rec_text(44.3, lane$y + 0.5, sprintf("**%s s**", lane$length), 14, hjust = 0, colour = ink) +
      rec_text(44.5, lane$y - 3.9, sprintf("%s indices", lane$n), 5.6, hjust = 0, colour = muted) +
      rec_text(79, lane$y, sprintf("*m* = **%s**<br>*r* = **%s**%s", lane$m, sprintf("%.2f", lane$r), width), 6.6, hjust = 0, colour = ink, lineheight = 1.35)
  }
  p <- p + rec_chevron(92.75, 47, flow, s = 2.2)

  # (3) The reference and the channels: the CSD (the regions of rule 7 coloured) and the linked mastoids (TP9, TP10)
  csd <- electrodes |>
    filter(!channel %in% c("TP9", "TP10")) |>
    mutate(fill = unname(region_fills[channel_region(channel)]))
  mastoids <- mutate(electrodes, fill = if_else(channel %in% c("TP9", "TP10"), warn, "#8A93A0"))
  hx <- 108
  tx <- 122.6
  p <- p +
    rec_head(hx, 82.5, 12.5, csd, halo = TRUE, outline = ink) +
    rec_text(tx, 90.7, "HIGH DENSITY", 5, hjust = 0, colour = muted) +
    rec_text(tx, 87.1, "**CSD**", 10.5, hjust = 0, colour = ink) +
    rec_text(tx, 83.5, "local activity", 6.2, hjust = 0, colour = ink) +
    rec_tick(tx, 78.5, ok, s = 0.8, linewidth = 0.55) +
    rec_text(tx + 2.2, 78.5, "whole-scalp mean", 5.6, hjust = 0, colour = ink) +
    rec_tick(tx, 75.7, ok, s = 0.8, linewidth = 0.55) +
    rec_text(tx + 2.2, 75.7, sprintf("&#43; %s regional indices", n_regional), 5.6, hjust = 0, colour = ink) + # "+ ": a list in markdown
    annotate("segment", x = hx, xend = hx, y = 69.5, yend = 51, colour = warn, linewidth = 0.35, linetype = "22") +
    annotate("point", x = hx, y = 60.2, colour = warn, size = 6) +
    rec_text(hx, 60.3, "<span style='color:white'>**≠**</span>", 10) +
    rec_text(hx + 4, 60.2, "never pool<br>or compare", 6.2, hjust = 0, colour = ink, lineheight = 1.15) +
    rec_head(hx, 37, 12.5, mastoids, marked = c("TP9", "TP10"), web = warn, outline = ink) +
    rec_text(tx, 46.4, "LOW DENSITY", 5, hjust = 0, colour = muted) +
    rec_text(tx, 40.9, "**Linked<br>mastoids**", 10.5, hjust = 0, colour = ink, lineheight = 1.05) +
    rec_text(tx, 35.1, "shared activity", 6.2, hjust = 0, colour = ink) +
    rec_tick(tx, 31.4, ok, s = 0.8, linewidth = 0.55) +
    rec_text(tx + 2.2, 31.4, "whole-scalp mean", 5.6, hjust = 0, colour = ink) +
    rec_chevron(117.25, 15.25, flow, direction = "down", s = 1.5)

  # (4) What to report, and how to interpret
  items <- c("window length", "τ (ms), *m*, *r*", "reference", "channels", "band & sampling rate", "software version")
  report <- rec_chips(items, 35, 6.75, width = 62, fill = ink_soft, colour = NA, text = "white", size = 6.3, h = 3.5, gap = 1.1, row_gap = 1.2, r = 6, tick = ok_light)
  f <- 10^seq(0, 1.7, length.out = 80)
  spectrum <- tibble(X = 101.6 + log10(f) * 5.4 / 1.7, Y = 9.7 - 0.9 * log10(f) * 5.5 / 1.7 + 2.3 * exp(-(log10(f) - 1)^2 / 0.006))
  p <- p + rec_box(0, 140, 0, 13.5, fill = ink, colour = NA, r = 7) +
    rec_number(4.2, 6.75, 4, fill = "white", colour = ink) +
    rec_text(8.6, 6.75, "<span style='color:white'>**Report &<br>interpret**</span>", 8.6, hjust = 0, lineheight = 1.1) +
    report$layers +
    rec_box(99.5, 138.2, 1.8, 11.7, fill = "#FFC857", colour = NA, r = 4) +
    annotate("path", x = c(101.2, 101.2, 107.6), y = c(10.6, 2.9, 2.9), colour = ink, linewidth = 0.3) +
    geom_path(data = spectrum, aes(X, Y), colour = ink, linewidth = 0.55, lineend = "round") +
    rec_text(109.4, 6.75, "**Interpret**<br>name what the index computes;<br>test if the spectrum explains it", 6, hjust = 0, colour = ink, lineheight = 1.25)

  p +
    coord_fixed(xlim = c(0, 140), ylim = c(0, top), expand = FALSE, clip = "off") +
    theme_void() +
    theme(plot.background = element_rect(fill = "white", colour = NA))
}

# The pieces of plot_recommendations(), in its units (0.05 in); text sizes in pt
rec_text <- function(x, y, label, size = 7, hjust = 0.5, vjust = 0.5, colour = "black", lineheight = 1.2, angle = 0, fill = NA) {
  ggtext::geom_richtext(
    data = tibble(x = x, y = y, label = label), aes(x, y, label = label), size = size / .pt, hjust = hjust, vjust = vjust,
    colour = colour, fill = fill, label.colour = NA, label.padding = unit(if (is.na(fill)) 0 else 1, "pt"), lineheight = lineheight, angle = angle
  )
}
rec_box <- function(xmin, xmax, ymin, ymax, fill = "white", colour = "grey55", r = 3, linewidth = 0.3) {
  ggforce::geom_shape(
    data = tibble(x = c(xmin, xmax, xmax, xmin), y = c(ymin, ymin, ymax, ymax)), aes(x, y),
    fill = fill, colour = colour, radius = unit(r, "pt"), linewidth = linewidth
  )
}
# The width of labels (without their markup), in the units of the canvas
rec_width <- function(labels, size, bold = FALSE) {
  plain <- str_remove_all(labels, "<[^>]+>|\\*")
  # At a high resolution: at 72 dpi, the widths are those of hinted glyphs, about 10% narrower than drawn
  systemfonts::string_width(plain, family = "sans", size = size, res = 7200, weight = if_else(bold, "bold", "normal")) / 7200 / 0.05
}
rec_chevron <- function(x, y, colour, direction = "right", s = 2) {
  shape <- if (direction == "right") tibble(x = x + c(-s / 2, s / 2, -s / 2), y = y + c(s, 0, -s)) else tibble(x = x + c(-s, 0, s), y = y + c(s / 2, -s / 2, s / 2))
  geom_path(data = shape, aes(x, y), colour = colour, linewidth = 0.9, lineend = "round", linejoin = "round")
}
rec_number <- function(x, y, n, fill = "grey20", colour = "white") {
  list(geom_point(data = tibble(x = x, y = y), aes(x, y), size = 6, colour = fill), rec_text(x, y, sprintf("**%s**", n), 8.5, colour = colour))
}
rec_tick <- function(x, y, colour, s = 1, linewidth = 0.5) {
  geom_path(data = tibble(x = x + s * c(0, 0.6, 1.8), y = y + s * c(0, -0.6, 0.8)), aes(x, y), colour = colour, linewidth = linewidth, lineend = "round", linejoin = "round")
}
# A stage: its panel, number and title
rec_stage <- function(xmin, xmax, ymin, ymax, n, name, fill, ink) {
  list(
    rec_box(xmin, xmax, ymin, ymax, fill = fill, colour = NA, r = 7), rec_number(xmin + 4.4, ymax - 4.8, n, fill = ink),
    rec_text(xmin + 8.6, ymax - 4.8, sprintf("**%s**", name), 8.6, hjust = 0, colour = ink)
  )
}
# Labels in rounded boxes, left-aligned from x and wrapped within a width, centred vertically on y (tick: the colour of
# a tick before each label, if any); the layers and the right edge of the widest row
rec_chips <- function(labels, x, y, width = Inf, bold = FALSE, fill = "white", colour = "grey60", text = "black", size = 6, h = 3, gap = 0.8,
                      row_gap = 0.9, pad = 1.1, r = 3, tick = NULL) {
  n <- length(labels)
  bold <- rep_len(bold, n)
  fill <- rep_len(fill, n)
  colour <- rep_len(colour, n)
  text <- rep_len(text, n)
  lead <- if (is.null(tick)) 0 else 2.3 # The room of the tick
  w <- rec_width(labels, size, bold) + 2 * pad + lead
  row <- integer(n)
  current <- 1
  used <- 0
  for (i in seq_len(n)) {
    if (used > 0 && used + w[i] > width) {
      current <- current + 1
      used <- 0
    }
    row[i] <- current
    used <- used + w[i] + gap
  }
  top <- y + (max(row) * h + (max(row) - 1) * row_gap) / 2
  left <- x + unlist(map(split(w, row), \(ws) c(0, cumsum(ws + gap))[seq_along(ws)]))
  middle <- top - h / 2 - (row - 1) * (h + row_gap)
  layers <- map(seq_len(n), \(i) list(
    rec_box(left[i], left[i] + w[i], middle[i] - h / 2, middle[i] + h / 2, fill = fill[i], colour = colour[i], r = r, linewidth = 0.3),
    if (!is.null(tick)) rec_tick(left[i] + pad, middle[i] + 0.05, tick, s = 0.85, linewidth = 0.55),
    if (is.null(tick)) {
      rec_text(left[i] + w[i] / 2, middle[i], if (bold[i]) paste0("**", labels[i], "**") else labels[i], size, colour = text[i])
    } else {
      rec_text(left[i] + pad + lead, middle[i], if (bold[i]) paste0("**", labels[i], "**") else labels[i], size, hjust = 0, colour = text[i])
    }
  ))
  list(layers = layers, right = max(left + w))
}
# A head (as in plot_location()) of radius R at (cx, cy), with its channels (columns x, y, fill; those in marked larger).
# halo: a halo around each coloured channel (its local activity); web: the colour of lines from each channel to the
# marked ones (their shared reference)
rec_head <- function(cx, cy, R, channels, marked = character(), halo = FALSE, web = NULL, outline = "grey40") {
  k <- R / 1.24 # The head and its nose span 1.24 (plot_location())
  shape <- tibble(t = seq(0, 2 * pi, length.out = 200), x = cx + 1.12 * k * cos(t), y = cy + 1.12 * k * sin(t))
  nose <- tibble(x = cx + k * c(-0.12, 0, 0.12), y = cy + k * c(1.11, 1.24, 1.11))
  ears <- bind_rows(
    tibble(t = seq(pi / 2, 3 * pi / 2, length.out = 40), x = cx + k * (-1.12 + 0.07 * cos(t)), y = cy + k * 0.2 * sin(t), side = "left"),
    tibble(t = seq(-pi / 2, pi / 2, length.out = 40), x = cx + k * (1.12 + 0.07 * cos(t)), y = cy + k * 0.2 * sin(t), side = "right")
  )
  channels <- mutate(channels, x = cx + k * x, y = cy + k * y)
  others <- filter(channels, !channel %in% marked)
  layers <- list(
    geom_polygon(data = shape, aes(x, y), fill = "white", colour = outline, linewidth = 0.45),
    geom_path(data = nose, aes(x, y), colour = outline, linewidth = 0.45, lineend = "round", linejoin = "round"),
    geom_path(data = ears, aes(x, y, group = side), colour = outline, linewidth = 0.45, lineend = "round")
  )
  if (!is.null(web)) {
    links <- tidyr::crossing(select(others, x, y), select(filter(channels, channel %in% marked), xend = x, yend = y))
    layers <- c(layers, list(geom_segment(data = links, aes(x = x, y = y, xend = xend, yend = yend), colour = web, linewidth = 0.12, alpha = 0.3)))
  }
  if (halo) layers <- c(layers, list(geom_point(data = others, aes(x, y, colour = I(fill)), size = 2.9, alpha = 0.22)))
  c(layers, list(
    geom_point(data = others, aes(x, y, fill = I(fill)), shape = 21, colour = "white", stroke = 0.2, size = 1.35),
    geom_point(data = filter(channels, channel %in% marked), aes(x, y, fill = I(fill)), shape = 21, colour = "white", stroke = 0.5, size = 2.4)
  ))
}

# A simulated EEG signal (1/f noise and bursts of alpha), standardized, for the drawings
rec_eeg <- function(seconds, sfreq, seed) {
  withr::with_seed(seed, {
    n <- seconds * sfreq
    f <- c(0, seq_len(n / 2), rev(seq_len(n / 2 - 1))) * sfreq / n
    noise <- Re(fft(complex(modulus = 1 / pmax(f, 0.5)^0.8, argument = runif(n, 0, 2 * pi)), inverse = TRUE))
  })
  t <- seq_len(n) / sfreq
  x <- noise / sd(noise) + 1.3 * pmax(0, sin(2 * pi * t / 5.3 + 1))^2 * sin(2 * pi * 10 * t)
  tibble(t = t, x = as.numeric(scale(x)))
}
# A chaotic oscillator, for the drawing of the embedding: n samples of the x of a Rössler system (a = b = 0.2,
# c = 5.7; fourth-order Runge-Kutta, 8 steps per sample), whose mean period (5.86) is that of the frequency (in Hz),
# standardized, after the samples skipped (the transient)
rec_oscillator <- function(n, sfreq, frequency = 10, skip = 500) {
  flow <- \(v) c(-v[2] - v[3], v[1] + 0.2 * v[2], 0.2 + v[3] * (v[1] - 5.7))
  h <- 5.86 * frequency / sfreq / 8
  v <- c(1, 1, 0)
  x <- numeric(n + skip)
  for (i in seq_along(x)) {
    for (j in 1:8) {
      k1 <- flow(v)
      k2 <- flow(v + h / 2 * k1)
      k3 <- flow(v + h / 2 * k2)
      k4 <- flow(v + h * k3)
      v <- v + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    }
    x[i] <- v[1]
  }
  tibble(t = seq_len(n) / sfreq, x = as.numeric(scale(x[-seq_len(skip)])))
}
