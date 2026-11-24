# Figures shared by analysis/1_parameters.qmd and paper/manuscript.qmd, so that the figures of the paper
# are those of the report. Sourced by both, after the tidyverse and easystats are loaded.

# Curves (columns <curve><x>) averaged across the channels of each recording, and the optimal values:
# per channel, and per recording (median across channels) placed on its curve. With floor = TRUE, each
# curve is shifted so that its minimum is at 0
get_curves <- function(data, curve, optimum, scale = 1, floor = FALSE) {
  keys <- c("participant_id", "task", "acquisition", "reference")
  curves <- data |>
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
    filter(!is.na(value)) |>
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
    scale_x_continuous(breaks = seq(1, params$embedding$dimension_max, by = 2)) +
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
