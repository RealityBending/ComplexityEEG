# TODO

What is left, to pick up the work with a new agent (rewritten on 2026-12-13). Read first: the Framing and the dated sections of [AGENTS.md](AGENTS.md), and [analysis/rules.md](analysis/rules.md). Remove an item once it is done, and record what was done in `AGENTS.md`, as usual.

## State on 2026-12-13

- **Computing is done.** No job of the project is running or waiting on Artemis, and every run is pulled. The reports read these runs in `data/features/`:

  | Directory | What it holds | Used by |
  |---|---|---|
  | `ds005385` | Calibration sample (108 participants, 432 recordings): spectral, signal-quality and embedding features, parameters and indices by length | Studies 1, 2, 4 |
  | `ds005385_fuzzy` | FuzzyEn and RCMSEn by length (108) | Studies 1, 2, 4 |
  | `ds005385_lz_lengths` | fLZc and LZs by length (108) | Studies 1, 2, 4 |
  | `ds005385_tiers` | Tier features of the 108, all channels | Studies 2, 3 (rule 7), 4 |
  | `ds005385_study3` | All features of the 608 participants (2,432 recordings) | Studies 3, 4 |
  | `ds005385_lz_tiers` | fLZc and LZs at their tier (608) | Studies 2, 3, 4 |
  | `ds005385_catch22` | The 22 catch22 descriptors, in 8-s windows (608; 16 used) | Study 3 (*Time-series descriptors*) |
  | `ds005486`, `ds005486_lz_lengths`, `ds005486_lz_tiers` | PREDICT (300 recordings; sub-020 day 0 excluded) | Study 4 |

- **Reports.** All four were re-rendered on 2026-12-13, with Study 4 and the catch22 descriptors in the flowchart (`workflow.dot`). Render `3_structure.qmd`, then `4_replication.qmd`, then the paper: the first two save the paper's numbers and figures of Studies 3 and 4 in `paper/figures/`.
- **Paper.** All four studies are drafted; the PDF was rendered on 2026-12-13, with the new colours of the structure figure.
- **Not committed:** everything since commit 7baaab4 (2026-11-30). Commit only when the user asks.

## Paper

1. **To be read by the user:** the Introduction (drafted 2026-11-29), the Discussions of Studies 1–4, Study 4 as a whole, the General Discussion with its figure of recommendations (`fig-recommendations`, `plot_recommendations()` of `figures.R`, which replaced the table on 2026-12-19; notes in the comment after it), and the abstract (drafted 2026-12-18; its numbers are written by hand in the YAML header and checked by the `abstract-check` chunk).
2. **Still to write:**
   - Possibly (offered to the user on 2026-12-18, not decided): the coverage of each community by the minimal set and the full map, in `3_structure.qmd` and `structure.rds`, so that the paper can say with numbers that the minimal set covers the frontal ordinal entropies least (AGENTS.md, 2026-12-18).
3. **To confirm with the user:** the reading of the families. With fLZc and LZs, the aperiodic family splits in two with all 608 participants (AGENTS.md, 2026-12-12). The families are therefore described on the four structures of the structure sample, while the other two families still hold in all five. This is Claude's reading, in `3_structure.qmd` (*Higher order*), the paper's Study 3, rule 12 of `rules.md` and `4_replication.qmd`.
4. **The time-series descriptors** (`3_structure.qmd`, *Time-series descriptors*, 2026-12-13): to be read by the user, and to decide whether they go into the paper. The descriptors are grouped by what they describe, with 16 of catch22's (its six complexity measures dropped as circular). The time-domain descriptors explain about as much of the scores as the spectral ones (median adjusted R² 0.88 against 0.86; both 0.93), and more for normality. Four scores follow one descriptor at |r| ≥ 0.95. Half of the 16 catch22 descriptors also correlate with an item of the structure at |r| ≥ 0.90 (e.g., `high_fluctuation` with RatEn, 0.99).
5. **Study 4:** the user's reading of its results. 18 of the 23 tests replicate. With the CSD, the partition into communities does not replicate, while the recommended indices do.

## Data

- **A short recording in the main condition.** sub-230, eyes closed, before the battery (structure sample) lasts 56 s, against 177–180 s for 99.8% of the recordings. It has 28 epochs, 10.7% rejected, so the exclusion rule (more than 50% rejected) keeps it; it has 25, 6 and 2 windows at 2, 8 and 16 s (channel median). Is it kept? sub-166, eyes open, after the battery (169 s) is the only other recording below 170 s. Found on 2026-12-13, not decided.

## Possible analyses (only if the user wants them; not planned)

- The direct test that fixing the parameters makes no difference: indices in 8-s windows with a delay of 5, 7 and 9 samples, and with each channel's own optimum; do they rank the participants the same way? It needs a new feature function, run on the cluster.
- Short (1–2 s) vs. long (8–16 s) windows as two aspects of EEG complexity (AGENTS.md, *Planned: short vs. long windows*).
- What the structure holds beyond the power spectrum: the structure of the residuals after the spectral features, or that of phase-randomized surrogates (`3_structure.qmd`, *Interpretation*).
- An EGA with the channels as items (Study 2).
- Report the `hierEGA()` bug to the EGAnet maintainers (AGENTS.md, 2026-11-28; the user's call).

## Housekeeping

- `workflow.dot`: the raw length in the frame of each recording ("183–294 s, median 186 s") is that of the 40 pilot recordings. `qc.csv` only records the length after cropping (`duration`), so updating it needs the raw lengths (e.g., from the BIDS sidecars).
- Keep `data/ds005385` (the 10 pilot participants) until the user says that the pipeline is final.

## Conventions

- The figures of the paper are built in [analysis/figures.R](analysis/figures.R) and also shown in a report (no figure for the paper only). Those of Studies 3 and 4 are made and saved by the *Paper Figures* sections of their reports, since the paper cannot compute them when rendered.
- Numbers in the prose are inline values computed from the features. After a change, re-render the report and the paper, and check that the prose still matches (directions, comparisons, indices named by hand); the paper's `stopifnot()` checks some of these. Quarto can exit with an error at cleanup on Dropbox while the HTML is complete: check the log for R errors.
- Render times on the main machine, with their caches: `1_parameters.qmd` about 5 min, `2_location.qmd` 4 min, `3_structure.qmd` 4 min (about 1 h without its cache), `4_replication.qmd` 1 min (about 25 min without its cache).
- `features.csv` is large (778 MB in `ds005385`, 1.06 GB in `ds005385_study3`): read only the columns needed (`data.table::fread(select = )`), and select before pivoting.
- The rules of `rules.md` are not tuned on the data they are applied to; a change made after the data are in is reported as such, with the result of the original rule.
- A new feature function runs into its own output directory, so that the other caches and their `params.json` stay valid. The reports join it on the identifiers and check with `stopifnot()` that its `params.json` differs from the others' only where expected.
- HPC sizing: on the hyperthreaded a40 and rtx nodes, a 1-CPU task is allocated a whole core, so it counts as 2 CPUs against the account's cap (550 CPUs, shared with the lab's other projects). A task spends about 3.4 min on start-up, so a fast function should take several recordings per task (16 for `tier_lz()`).
