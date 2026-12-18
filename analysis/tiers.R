# The rules of the calibration (rules.md): the parameters of the complexity indices (rules 1-3), their
# convergence (rule 4) and their tiers (rule 5), and the references and scalp locations of Study 2 (rules
# 6-7), and the window and settings of each index at its tier. Shared by 1_parameters.qmd, 2_location.qmd
# and the paper, so that they all apply the same rules.
# Needs the tidyverse and matrixStats.

# Start of the plateau of a false-neighbour curve (columns <prefix><m>, m = 1, 2, ...; rule 2): the
# first dimension after which one more dimension removes less than `gain` of the remaining false
# neighbours, or none are left (NA if never)
plateau_start <- function(data, prefix, gain = 0.05) {
  columns <- grep(paste0("^", prefix, "\\d+$"), names(data), value = TRUE)
  columns <- columns[order(as.integer(sub(prefix, "", columns, fixed = TRUE)))]
  curves <- as.matrix(data[columns])
  apply(curves, 1, \(y) which(1 - y[-1] / y[-length(y)] < gain | y[-length(y)] == 0)[1])
}

# The columns of the indices by length (Length_<index>[_m<m>]_<length>s) of the given indices, with
# dimension m for those that take one, at the given lengths: their index, length, and whether the
# index takes a dimension
length_columns <- function(columns, indices, m, lengths) {
  info <- stringr::str_match(columns, "^Length_(.+?)(?:_m(\\d+))?_(\\d+)s$")
  keep <- !is.na(info[, 1]) & info[, 2] %in% indices & (is.na(info[, 3]) | info[, 3] == m) & as.integer(info[, 4]) %in% lengths
  tibble(column = columns[keep], Index = info[keep, 2], length = as.integer(info[keep, 4]), embedded = !is.na(info[keep, 3]))
}

# One value per recording, reference, index and length: the mean across channels of their medians across
# windows (rule 4). `data` has the identifiers and the columns of length_columns()
length_values <- function(data, columns) {
  data |>
    select(participant_id, task, acquisition, reference, all_of(columns$column)) |>
    summarise(across(all_of(columns$column), \(x) mean(x, na.rm = TRUE)), .by = c(participant_id, task, acquisition, reference)) |>
    pivot_longer(all_of(columns$column), names_to = "column") |>
    mutate(value = if_else(is.nan(value), NA_real_, value)) |>
    left_join(select(columns, column, Index, length), by = "column") |>
    select(-column)
}

# Rule 4: the convergence of each index at each length against the reference length. In each condition
# and recording, the Spearman correlation across participants between the values at the length and at
# the reference length; their mean; and the lowest of the references. `r` is that of the sample, and
# `lower` the 2.5% quantile of the same statistic in `n_boot` samples of participants drawn with
# replacement (the same participants in all conditions, recordings and references).
convergence_rule <- function(values, reference_length = max(values$length), n_boot = 2000, seed = 42) {
  participants <- sort(unique(values$participant_id))
  indices <- sort(unique(values$Index[values$length == reference_length]))
  pairs <- distinct(filter(values, length < reference_length, Index %in% indices), Index, length) |> arrange(Index, length)
  groups <- distinct(values, task, acquisition, reference) |> arrange(reference, task, acquisition)

  # For each condition, recording and reference: participants x pairs, at the length (x) and at the
  # reference length (y, through the column of each pair's index)
  to_matrix <- function(v, rows, keys, key) {
    out <- matrix(NA_real_, length(rows), length(keys))
    i <- match(v$participant_id, rows)
    k <- match(key, keys)
    ok <- !is.na(i) & !is.na(k)
    out[cbind(i[ok], k[ok])] <- v$value[ok]
    out
  }
  matrices <- lapply(seq_len(nrow(groups)), \(g) {
    v <- semi_join(values, groups[g, ], by = c("task", "acquisition", "reference"))
    x <- to_matrix(v, participants, paste(pairs$Index, pairs$length), paste(v$Index, v$length))
    y <- to_matrix(filter(v, length == reference_length), participants, indices, filter(v, length == reference_length)$Index)
    column <- match(pairs$Index, indices)
    list(x = x, y = y, column = column, incomplete = which(colSums(is.na(x) | is.na(y[, column, drop = FALSE])) > 0))
  })

  # Spearman correlation of each column of x with its column of y. Columns without missing values in
  # the sample are ranked all at once; the others pair by pair, on the complete pairs, as cor() does
  spearman <- function(m, rows) {
    rx <- matrixStats::colRanks(m$x[rows, , drop = FALSE], ties.method = "average", preserveShape = TRUE)
    ry <- matrixStats::colRanks(m$y[rows, , drop = FALSE], ties.method = "average", preserveShape = TRUE)[, m$column, drop = FALSE]
    rx <- sweep(rx, 2, colMeans(rx))
    ry <- sweep(ry, 2, colMeans(ry))
    r <- colSums(rx * ry) / sqrt(colSums(rx^2) * colSums(ry^2))
    for (k in m$incomplete) {
      x <- m$x[rows, k]
      y <- m$y[rows, m$column[k]]
      ok <- !is.na(x) & !is.na(y)
      r[k] <- if (sum(ok) > 2) suppressWarnings(cor(x[ok], y[ok], method = "spearman")) else NA # NA: e.g., undefined in all windows
    }
    r
  }
  references <- split(seq_len(nrow(groups)), groups$reference)
  statistic <- function(rows) {
    r <- do.call(rbind, lapply(matrices, spearman, rows = rows)) # groups x pairs
    by_reference <- do.call(rbind, lapply(references, \(g) colMeans(r[g, , drop = FALSE], na.rm = TRUE)))
    apply(by_reference, 2, min) # The lowest reference (NA if one is undefined)
  }

  set.seed(seed)
  boot <- vapply(seq_len(n_boot), \(b) statistic(sample.int(length(participants), replace = TRUE)), numeric(nrow(pairs)))
  mutate(pairs, r = statistic(seq_along(participants)), lower = apply(boot, 1, quantile, probs = 0.025, na.rm = TRUE, names = FALSE))
}

# Rules 4-5: the convergence length of each index (the shortest length below the reference length from
# which the lower bound of its convergence is above `threshold` at that length and all longer ones; Inf
# if none) and its tier: short (1-2 s), medium (4-8 s) or long (12 s or none). The short and medium tiers
# are computed at the longest convergence length of their indices, the long tier at `long_length`.
tier_rule <- function(convergence, threshold = 0.90, long_length = 16) {
  convergence |>
    arrange(Index, length) |>
    summarise(converged = {
      ok <- !is.na(lower) & lower > threshold
      from <- which(rev(cumall(rev(ok))))[1]
      if (is.na(from)) Inf else length[from]
    }, .by = Index) |>
    mutate(Tier = factor(case_when(converged <= 2 ~ "Short", converged <= 8 ~ "Medium", .default = "Long"), levels = c("Short", "Medium", "Long"))) |>
    mutate(Length = if_else(Tier == "Long", long_length, max(converged)), .by = Tier)
}

# The column of each index (Length_<index>[_m<m>]_<length>s) at the length and dimension of its tier
# (`tiers`: Index and Tier; `settings`: Tier, Length and m), or with dimension `m` (that of the analysis by
# length) when the features have none with the dimension of the tier (only the correlation dimension and
# distribution entropy have m = 5 at 16 s, from complexity_long_tier())
tier_columns_at <- function(tiers, settings, embedded, columns, m) {
  tiers |>
    mutate(Tier = as.character(Tier)) |>
    left_join(mutate(settings, Tier = as.character(Tier)) |> select(Tier, length = Length, dimension = m), by = "Tier") |>
    mutate(
      column = if_else(Index %in% embedded, paste0("Length_", Index, "_m", dimension, "_", length, "s"), paste0("Length_", Index, "_", length, "s")),
      available = column %in% columns,
      column = if_else(available, column, str_replace(column, "_m\\d+_", paste0("_m", m, "_")))
    )
}

# Rules 1-3: the parameters of each tier at its length, from the estimates of the channels (the 10-20
# system) of all recordings, conditions and references (`data`: one row per channel, with the columns of
# embedding_by_length() and embedding_tiers()). The delay (samples) stays `delay` unless their median
# differs from it by more than a sample; the dimension is the most frequent start of the plateau (with
# its share of the channels, and the dimension with thresholds of 2% and 10%); the tolerance is the
# median at that length and dimension, rounded to 0.01 SD (NA if not estimated there).
tier_parameters <- function(data, lengths, delay = 7) {
  most_frequent <- function(x) as.integer(names(which.max(table(x))))
  map(lengths, \(L) {
    delays <- data[[paste0("Delay_Fraser1986_", L, "s")]]
    prefix <- paste0("QC_FNN_", L, "s_m")
    plateau <- plateau_start(data, prefix)
    m <- most_frequent(plateau)
    tolerance <- data[[paste0("Tolerance_MaxApEn_m", m, "_", L, "s")]]
    tibble(
      Length = L,
      Delay_median = median(delays, na.rm = TRUE),
      Delay = if (abs(median(delays, na.rm = TRUE) - delay) > 1) median(delays, na.rm = TRUE) else delay,
      m = m,
      m_share = mean(plateau == m, na.rm = TRUE),
      m_2 = most_frequent(plateau_start(data, prefix, gain = 0.02)),
      m_10 = most_frequent(plateau_start(data, prefix, gain = 0.10)),
      Tolerance_median = if (is.null(tolerance)) NA_real_ else median(tolerance, na.rm = TRUE),
      Tolerance = round(Tolerance_median, 2)
    )
  }) |>
    list_rbind()
}

# Study 2 (rules 6-7) --------------------------------------------------------------------------------

# The region of each channel of the 10-10 system (rule 7): frontal (Fp, AF and F1-F8, Fz), posterior (P,
# PO and O) or central (the others: FC, FT, C, T, CP and TP)
channel_region <- function(channels) {
  case_when(
    str_detect(channels, "^(Fp|AF|F)([0-9]+|z)$") ~ "Frontal",
    str_detect(channels, "^(P|PO|O)([0-9]+|z)$") ~ "Posterior",
    .default = "Central"
  )
}

# The Spearman correlation of each column of x with the same column of y (rows: the same participants).
# Columns without missing values are ranked all at once; the others pair by pair, on the complete pairs
col_spearman <- function(x, y) {
  rx <- matrixStats::colRanks(x, ties.method = "average", preserveShape = TRUE)
  ry <- matrixStats::colRanks(y, ties.method = "average", preserveShape = TRUE)
  rx <- sweep(rx, 2, colMeans(rx))
  ry <- sweep(ry, 2, colMeans(ry))
  r <- colSums(rx * ry) / sqrt(colSums(rx^2) * colSums(ry^2))
  for (k in which(colSums(is.na(x) | is.na(y)) > 0)) {
    ok <- !is.na(x[, k]) & !is.na(y[, k])
    r[k] <- if (sum(ok) > 2) suppressWarnings(cor(x[ok, k], y[ok, k], method = "spearman")) else NA
  }
  r
}

# Rule 6: are the other references (e.g., the linked mastoids) good enough, against `against` (the CSD)?
# `values`: one value per recording, reference and index (participant_id, task, acquisition, reference,
# Index, value: the mean across the channels present for all references); `quality`: the signal-quality
# features, averaged across the same channels (participant_id, task, acquisition, reference, Feature,
# value). In each condition: the Spearman correlation across participants with the values of `against`
# (recordings before the battery), with the lower bound of its 95% bootstrap interval (`n_boot` samples of
# participants, the same in all conditions and references); the test-retest reliability (before vs.
# after); and the largest |rho| with the signal-quality features (before). Returns one row per index,
# condition and reference (`against` included, for its reliability and noise).
reference_rule <- function(values, quality, against = "csd", n_boot = 2000, seed = 42) {
  participants <- sort(unique(values$participant_id))
  indices <- sort(unique(values$Index))
  features <- sort(unique(quality$Feature))
  to_matrix <- function(v, columns, key) {
    out <- matrix(NA_real_, length(participants), length(columns), dimnames = list(participants, columns))
    out[cbind(match(v$participant_id, participants), match(v[[key]], columns))] <- v$value
    out
  }
  get <- function(data, columns, key, condition, ref, recording) {
    to_matrix(filter(data, task == condition, reference == ref, acquisition == recording), columns, key)
  }

  set.seed(seed)
  samples <- replicate(n_boot, sample.int(length(participants), replace = TRUE))
  others <- setdiff(sort(unique(values$reference)), against)
  map(sort(unique(values$task)), \(condition) {
    base <- get(values, indices, "Index", condition, against, "pre")
    map(c(against, others), \(ref) {
      pre <- get(values, indices, "Index", condition, ref, "pre")
      post <- get(values, indices, "Index", condition, ref, "post")
      q <- get(quality, features, "Feature", condition, ref, "pre")
      noise_r <- abs(suppressWarnings(cor(pre, q, method = "spearman", use = "pairwise.complete.obs")))
      out <- tibble(
        Index = indices, task = condition, reference = ref,
        reliability = col_spearman(pre, post),
        noise = apply(noise_r, 1, \(x) if (all(is.na(x))) NA_real_ else max(x, na.rm = TRUE)),
        noise_feature = features[apply(noise_r, 1, \(x) if (all(is.na(x))) NA_integer_ else which.max(x))]
      )
      if (ref == against) {
        return(mutate(out, agreement = NA_real_, lower = NA_real_))
      }
      boot <- apply(samples, 2, \(s) col_spearman(pre[s, , drop = FALSE], base[s, , drop = FALSE]))
      mutate(out,
        agreement = col_spearman(pre, base),
        lower = apply(matrix(boot, nrow = length(indices)), 1, quantile, probs = 0.025, na.rm = TRUE, names = FALSE)
      )
    }) |>
      list_rbind()
  }) |>
    list_rbind()
}

# Rule 6, the criteria: in each condition, the lower bound of the agreement above `agreement`, a
# reliability at most `reliability` below that of `against`, and a largest |rho| with the signal-quality
# features at most `noise` above that of `against`; the worse condition counts, and an index that fails
# one criterion is flagged. One row per index and reference (other than `against`).
reference_criteria <- function(rule, against = "csd", agreement = 0.80, reliability = 0.05, noise = 0.10) {
  base <- rule |>
    filter(reference == against) |>
    select(Index, task, reliability_against = reliability, noise_against = noise)
  rule |>
    filter(reference != against) |>
    left_join(base, by = c("Index", "task")) |>
    summarise(
      rho = min(agreement), # The agreement (point estimate)
      lower = min(lower),
      reliability_diff = min(reliability - reliability_against),
      noise_diff = max(noise - noise_against),
      .by = c(Index, reference)
    ) |>
    mutate(
      fails_agreement = is.na(lower) | lower <= agreement,
      fails_reliability = is.na(reliability_diff) | reliability_diff < -reliability,
      fails_noise = is.na(noise_diff) | noise_diff > noise,
      flagged = fails_agreement | fails_reliability | fails_noise
    )
}

# Rule 7: the correlation across participants between the frontal and the posterior values of each index
# (recordings before the battery), divided by the square root of the product of their test-retest
# reliabilities (NA when one is not positive). `values`: one value per recording, reference, index and
# region (participant_id, task, acquisition, reference, Index, Region, value). One row per index,
# condition and reference.
region_rule <- function(values) {
  values |>
    filter(Region %in% c("Frontal", "Posterior")) |>
    pivot_wider(id_cols = c(participant_id, task, reference, Index), names_from = c(Region, acquisition), values_from = value) |>
    summarise(
      r = cor(Frontal_pre, Posterior_pre, method = "spearman", use = "complete.obs"),
      reliability_frontal = cor(Frontal_pre, Frontal_post, method = "spearman", use = "complete.obs"),
      reliability_posterior = cor(Posterior_pre, Posterior_post, method = "spearman", use = "complete.obs"),
      .by = c(task, reference, Index)
    ) |>
    mutate(disattenuated = r / sqrt(if_else(reliability_frontal > 0 & reliability_posterior > 0, reliability_frontal * reliability_posterior, NA_real_)))
}

# Rule 7, the criterion (with `reference`, the CSD): an index is regional when its disattenuated
# correlation is below `threshold` in all conditions (0.50; 0.80 when the rule was written, until
# 2026-11-26, rules.md), uniform when it is not, and undecided when it is undefined in a condition (a
# reliability not positive) and below the threshold in the others
region_criteria <- function(rule, reference = "csd", threshold = 0.50) {
  rule |>
    filter(.data$reference == .env$reference) |>
    summarise(
      below = sum(disattenuated < threshold, na.rm = TRUE),
      undefined = sum(is.na(disattenuated)),
      conditions = n(),
      .by = Index
    ) |>
    mutate(Pattern = case_when(
      below == conditions ~ "Regional",
      below + undefined == conditions & undefined > 0 ~ "Undecided",
      .default = "Uniform"
    ))
}

# The window and settings of each index at its tier, as the index tables of the paper and of 1_parameters.qmd
# write them. `indices`: analysis/indices.csv; `tier_indices`: the tiers of a run's params.json (those of the
# tier features); `params`: the parameters of a run, for the embedding features (computed in its windows of
# the complexity indices, with its dimension). Adds the tier (NA for the embedding features) and its length, m,
# r and w, and Window (the window, with m and r or w where the index takes them) and Parameters (Window, then
# the fixed settings of indices.csv)
index_settings <- function(indices, tier_indices, params) {
  tiers <- imap(tier_indices, \(t, tier) tibble(index = unlist(t$indices), tier = tier, length = t$length, m = t$dimension, r = t$tolerance, w = t$fuzzy_width %||% NA)) |>
    list_rbind()
  uses_tolerance <- c("SampEn", "ApEn", "K2En") # The indices that take the tolerance of their tier (FuzzyEn takes its width)
  indices |>
    left_join(tiers, by = "index") |>
    mutate(
      length = coalesce(length, params$complexity$window_length), m = coalesce(m, params$complexity$dimension),
      Window = case_when(
        index %in% uses_tolerance ~ sprintf("%d s, *m* = %d, *r* = %.2f", length, m, r),
        index == "FuzzyEn" ~ sprintf("%d s, *m* = %d, *w* = %.2f", length, m, w),
        uses == "embedding" | index %in% c("FNN_Floor", "Tolerance", "ApEnMax") ~ sprintf("%d s, *m* = %d", length, m),
        .default = sprintf("%d s", length)
      ),
      Parameters = if_else(settings == "", Window, paste0(Window, "; ", settings))
    )
}
