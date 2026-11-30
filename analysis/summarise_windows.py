"""Summarise the values of each window (features_epochs.csv.gz) into what the reports need, so that the
epoch-level file can stay on the HPC (about 6.7 GB gzipped for the 432 recordings of the calibration).

Writes features_windows.csv.gz next to it: one row per recording, reference and half of the recording
(the windows that start in its first or second half), with
- <column>, for each Length_ column: the median of each channel's windows in that half, averaged across
  the channels of the analysis by length (the 19 of the 10-20 system), for the split-half reliability;
- Windows_<L>s: the number of windows of each length (summed across channels), and Undefined_<column>:
  the number of undefined windows of the index, for the proportion of undefined windows.

The file is read in chunks of rows. The rows of a recording are consecutive (make_features.py writes the
recordings one after the other), so that each recording is summarised once all its rows are read; a
recording found twice stops the script.

Usage (from the repository root):
    python analysis/summarise_windows.py data/features/ds005385
"""

import argparse
import json
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd

RECORDING = ["participant_id", "session", "task", "acquisition", "run"]  # BIDS entities (those in the file)


def summarise(rows, keys, n_epochs, channels):
    """The summaries of the rows of complete recordings."""
    rows = rows[rows["channel"].isin(channels)]
    columns = [c for c in rows if c.startswith("Length_")]
    length = {c: re.search(r"_(\d+)s$", c).group(1) for c in columns}
    half = pd.Series(np.where(rows["epoch"] < n_epochs / 2, "first", "second"), index=rows.index, name="half")
    groups = [rows[k] for k in keys] + [half]

    # Median of each channel's windows in each half, averaged across channels (NaN: no defined window)
    medians = rows[columns].groupby([*groups, rows["channel"]], sort=False, dropna=False).median()
    values = medians.groupby(level=[*keys, "half"], sort=False, dropna=False).mean()

    # The rows that start a window of a length are those where an index of that length is defined. Until 2026-11-30,
    # those of Katz's dimension or fuzzy entropy, which are defined in every window (the same rows), but a run need
    # not have them at every length (ds005486 has no Katz's dimension at 24 and 32 s, where only complexity_added()
    # computes indices; in Dortmund, complexity_tiers() computed it there)
    by_length = {}
    for c in columns:
        by_length.setdefault(length[c], []).append(c)
    starts = {L: rows[by_length[L]].notna().any(axis=1) for L in sorted(by_length, key=int)}
    counts = pd.DataFrame(
        {f"Windows_{L}s": s for L, s in starts.items()} | {f"Undefined_{c}": starts[length[c]] & rows[c].isna() for c in columns}
    )
    counts = counts.groupby(groups, sort=False, dropna=False).sum()
    return pd.concat([values, counts], axis=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("features", type=Path, help="Output directory of make_features.py (e.g., data/features/ds005385).")
    parser.add_argument("--chunksize", type=int, default=50_000, help="Rows read at a time.")
    args = parser.parse_args()

    file = args.features / "features_epochs.csv.gz"
    if not file.exists():
        print(f"No epoch-level file in {args.features}: nothing to summarise")
        return
    params = json.loads((args.features / "params.json").read_text())
    n_epochs = params["max_duration"] / params["epoch_duration"]
    channels = params["by_length"]["channels"]
    header = pd.read_csv(file, nrows=0).columns
    keys = [c for c in RECORDING if c in header] + ["reference"]
    columns = [c for c in header if not c.startswith("Length") or c.startswith("Length_")]  # Not LengthR02_ (dropped)

    summaries, leftover = [], None
    for chunk in pd.read_csv(file, usecols=columns, chunksize=args.chunksize):
        if leftover is not None:
            chunk = pd.concat([leftover, chunk], ignore_index=True)
        # The last recording of the chunk may continue in the next one
        last = np.ones(len(chunk), dtype=bool)
        for k in keys[:-1]:
            last &= (chunk[k] == chunk[k].iloc[-1]).to_numpy()
        summaries.append(summarise(chunk[~last], keys, n_epochs, channels))
        leftover = chunk[last]
        print(f"{sum(len(s) for s in summaries) // (2 * 3)} recordings", flush=True)
    summaries.append(summarise(leftover, keys, n_epochs, channels))

    out = pd.concat(summaries).copy()  # copy() defragments (PerformanceWarning)
    if out.index.duplicated().any():
        raise SystemExit("A recording is not in consecutive rows: summarise the whole file at once instead")
    tmp = args.features / f"features_windows.{os.getpid()}.tmp.csv.gz"
    out.reset_index().to_csv(tmp, index=False)
    tmp.replace(args.features / "features_windows.csv.gz")
    print(f"{len(out)} rows ({out.shape[1]} columns) saved to {args.features / 'features_windows.csv.gz'}")


if __name__ == "__main__":
    main()
