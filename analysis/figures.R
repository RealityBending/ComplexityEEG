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
# line across its half-violins, labelled (`label`, a function of `tiers`) in the panel of `task`
tier_marks <- function(tiers, column, task, label = NULL) {
  marks <- mutate(tiers, position = match(Length, unlist(params$by_length$lengths)), y = .data[[column]])
  c(
    geom_segment(data = marks, aes(x = position - 0.45, xend = position + 0.45, y = y, yend = y), inherit.aes = FALSE, linewidth = 0.6, color = "black"),
    if (!is.null(label)) {
      geom_label(
        data = mutate(marks, label = label(tiers), task = task), aes(x = position, y = y, label = label), inherit.aes = FALSE,
        size = 2, label.size = 0, label.padding = unit(1, "pt"), fill = "white", vjust = 1.6, lineheight = 0.9
      )
    }
  )
}

# Figure of the paper (Study 1): one column per parameter. Top: the curves it is chosen from, in the
# windows of the complexity indices (all channels), with one reference for legibility. Bottom: its
# optimal values by window length (channels of the analysis by length), with all references, and, with
# `tiers` (tier_parameters() of tiers.R, with Tier), the lengths of the tiers shaded, with the dimension and
# tolerance chosen there. `data` has one row per channel, with the reference labelled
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
  length_tolerance <- plot_lengths(by_length, paste0("Tolerance_MaxApEn_m", params$complexity$dimension), facet, tiers = tiers) +
    labs(y = "Tolerance (SD)") +
    theme_figure
  if (!is.null(tiers)) { # The dimension and tolerance of each tier; the tolerance of a tier with another dimension is off its half-violins
    last_task <- max(as.character(data$task)) # The bottom panel
    length_dimension <- length_dimension + tier_marks(tiers, "m", last_task)
    length_tolerance <- length_tolerance +
      tier_marks(tiers, "Tolerance", last_task, \(t) if_else(t$m == params$complexity$dimension, sprintf("%.2f", t$Tolerance), sprintf("%.2f\n(m = %d)", t$Tolerance, t$m)))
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
# from tier_parameters() with Tier, and `embedded` the indices that take the dimension (in bold). The values are
# printed, so the colours only guide the eye: convergence in four bins (one hue; 0.90 is the threshold of the
# rule), reliability in a lighter hue, change in two hues around grey (capped at ±100%)
plot_tiers <- function(convergence, tiers, settings, reliability, change, embedded = character(), text_size = 1.75, label_size = 5.2) {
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
    mutate(Strip = sprintf("**%s**<br>%g-s windows<br>*m* = %d<br>*r* = %.2f SD<br>%d indices", Tier, Length, m, Tolerance, n))
  blocks <- c(
    Convergence = paste0("Convergence with the ", max(lengths), "-s windows\n(by window length, s)"),
    Reliability = "Reliability\n(at the tier's length)",
    Change = "Change\nof value"
  )
  columns <- c(as.character(lengths[lengths < max(lengths)]), "Split-half", "Test–retest", paste0(min(lengths), "–", max(lengths), " s"))
  r_text <- \(x) if_else(is.na(x), "", sub("^(-?)0\\.", "\\1.", sprintf("%.2f", x))) # APA: no leading zero
  bins <- c("< 0.80" = "#F1F3F6", "0.80–0.90" = "#C8D9EC", "0.90–0.95" = "#6E9FD1", "≥ 0.95" = "#2F6AA8")
  reliability_colors <- colorRampPalette(c("#FBF7EE", "#E9D7AE", "#C9A55A"))(101) # From 0.40 (or less) to 1
  change_colors <- colorRampPalette(c("#B2591B", "#E7B98F", "#EDEDED", "#9FB6D9", "#3D5FA8"))(101) # Decrease, none, increase

  cells <- bind_rows(
    convergence |>
      mutate(
        Block = blocks[["Convergence"]], Column = as.character(length),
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
    filter(as.character(Length) %in% columns) |>
    transmute(Strip = factor(Strip, levels = strips$Strip), Block = factor(blocks[["Convergence"]], levels = blocks), x = match(as.character(Length), columns), ymax = n + 0.5)

  ggplot(cells, aes(x = Column, y = Index)) +
    geom_tile(aes(fill = fill), color = "white", linewidth = 0.4) +
    geom_text(aes(label = text, color = dark), size = text_size) +
    geom_rect(data = outline, aes(xmin = x - 0.5, xmax = x + 0.5, ymin = 0.5, ymax = ymax), inherit.aes = FALSE, fill = NA, color = "black", linewidth = 0.5) +
    facet_grid(Strip ~ Block, scales = "free", space = "free", switch = "y") +
    scale_fill_identity(guide = "legend", breaks = unname(bins), labels = names(bins), name = "Convergence (lower bound of ρ)") +
    scale_color_manual(values = c(`TRUE` = "white", `FALSE` = "grey15"), guide = "none") +
    scale_x_discrete(position = "top", expand = c(0, 0)) +
    scale_y_discrete(labels = \(x) if_else(x %in% embedded, paste0("**", nice(x), "**"), nice(x)), expand = c(0, 0)) +
    labs(x = NULL, y = NULL) +
    theme_minimal(base_size = 7) +
    theme(
      panel.grid = element_blank(),
      axis.text.y.left = ggtext::element_markdown(size = label_size, color = "grey10"),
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
# region_rule() of tiers.R). (c) Rule 6: the agreement of the mastoid values with the CSD values of the same
# recordings, against the test-retest reliability of the CSD values (`rule6`: reference_rule(); `criteria6`:
# reference_criteria(), whose reliability and signal-quality criteria make the hollow points). (d) The correlations
# between channels with the CSD of every index (`correlations`: channel_correlations()), by tier (`tiers`: tier_rule()),
# from the most to the least uniform (rule 7), the channels from front to back (`electrodes`: channel, x, y, from
# electrodes.csv). The references are codes (average, mastoids, csd), labelled by `references`. The colours of the
# correlations are those of the other figures of the paper (blue negative, red positive)
plot_location <- function(seeds, rule7, rule6, criteria6, correlations, tiers, electrodes, exemplars, condition, references,
                          threshold = 0.50, n_col = 18) {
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
    labs(title = "a  Three patterns across the scalp", subtitle = "Each channel's ρ with the posterior mean (outlined)") +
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
  p_rule7 <- ggplot(dots, aes(x, reference)) +
    scale_y_discrete() + # Discrete before the shading
    annotate("rect", xmin = -Inf, xmax = threshold, ymin = -Inf, ymax = Inf, fill = "grey94") +
    annotate("text", x = limits[1] + 0.02, y = length(references) + 0.45, label = paste0("Regional (< ", sub("^0", "", sprintf("%.2f", threshold)), ")"), hjust = 0, size = 1.9, color = "grey35") +
    geom_vline(xintercept = threshold, linetype = "dashed", linewidth = 0.3) +
    ggdist::stat_dots(side = "both", binwidth = 0.022, color = "grey60", fill = "grey60", overflow = "compress") +
    geom_point(data = \(x) filter(x, Index %in% names(exemplars)), aes(color = Index), size = 1.8) +
    scale_color_manual(values = exemplar_colors, guide = "none") +
    scale_x_continuous(limits = limits, breaks = c(-0.5, 0, 0.5, 1)) +
    labs(x = "Frontal vs. posterior means (disattenuated ρ)", y = NULL, title = "b  The reference decides whether the scalp is uniform", subtitle = "Each dot is an index") +
    theme_panel

  # (c) Rule 6: the mastoids against the CSD (same recordings) vs. the CSD against itself (after the battery)
  agreement <- rule6 |>
    filter(task == condition, reference == "mastoids") |>
    select(Index, agreement) |>
    inner_join(filter(rule6, task == condition, reference == "csd") |> select(Index, retest = reliability), by = "Index") |>
    left_join(criteria6 |> filter(reference == "mastoids") |> transmute(Index, worse = fails_reliability | fails_noise), by = "Index") |>
    mutate(label = if_else(Index %in% names(exemplars) | agreement < retest - 0.1 | agreement < 0.6, short_name(Index), NA_character_))
  p_rule6 <- ggplot(agreement, aes(retest, agreement)) +
    geom_abline(linetype = "dashed", linewidth = 0.3) +
    annotate("text", x = 0.02, y = 0.99, label = "Mastoids agree with the CSD\nmore than the CSD with itself", hjust = 0, vjust = 1, size = 1.9, color = "grey35", lineheight = 0.9) +
    geom_point(aes(shape = worse), size = 1.3, color = "grey35", fill = "white", stroke = 0.4) +
    geom_point(data = \(x) filter(x, Index %in% names(exemplars)), aes(color = Index), size = 1.8) +
    ggrepel::geom_text_repel(aes(label = label), size = 1.8, min.segment.length = 0.1, segment.size = 0.2, seed = 1, na.rm = TRUE) +
    scale_shape_manual(values = c(`FALSE` = 16, `TRUE` = 21), labels = c("Measured as well", "Less reliable or noisier"), name = "Mastoids") +
    scale_color_manual(values = exemplar_colors, guide = "none") +
    coord_equal(xlim = c(0, 1), ylim = c(0, 1)) +
    labs(x = "CSD, before vs. after the battery (ρ)", y = "Mastoids vs. CSD,\nsame recordings (ρ)", title = "c  Mastoids: different, not worse", subtitle = "Each dot is an index") +
    theme_panel

  # (d) The matrices with the CSD, by tier: every tier starts a row of its own (empty panels complete the rows)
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
    labs(x = NULL, y = NULL, title = "d  Correlations between channels with the CSD, every index by tier",
      subtitle = "Channels from front to back; in each tier, from the most to the least uniform (b)") +
    theme_void(base_size = 7) +
    title_theme +
    theme(
      strip.text = element_text(size = 4.3, margin = margin(b = 0.5)), panel.spacing = unit(1.5, "pt"),
      legend.position = "bottom", legend.key.height = unit(5, "pt"), legend.key.width = unit(22, "pt"),
      legend.text = element_text(size = 6), legend.title = element_text(size = 6.5)
    )
  tier_rows <- summarise(slots, row = mean(row), .by = Tier)
  tier_labels <- ggplot(tier_rows, aes(x = 0, y = -row, label = Tier)) +
    geom_text(angle = 90, size = 2.3, fontface = "bold") +
    scale_y_continuous(limits = c(-max(slots$row) - 0.5, -0.5)) +
    theme_void()

  top <- p_maps + (p_rule7 / p_rule6 + patchwork::plot_layout(heights = c(1, 1.5))) + patchwork::plot_layout(widths = c(1.1, 1))
  bottom <- tier_labels + p_matrices + patchwork::plot_layout(widths = c(0.03, 1))
  patchwork::wrap_elements(top) / patchwork::wrap_elements(bottom) + patchwork::plot_layout(heights = c(1.15, 1))
}
