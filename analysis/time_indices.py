"""Computation time of the complexity indices, to choose between interchangeable ones.

Times the indices of complexity_by_length(), complexity_added(), fuzzy_rcmse_indices() and lz_indices() (the same
calls, with the same settings) in the
windows of the chosen length and dimension (PARAMS["complexity"]), in the 10-20 channels of a few
local recordings (average reference), one index, channel and window at a time, and saves the
median time per window. Times depend on the machine, on what else runs on it and on NeuroKit2's
code, so only large differences (e.g., an order of magnitude) should be read. Run it on an idle
machine, not on the HPC.

Output: data/features/<dataset>/timing.csv, one row per index (median and IQR in ms per window,
number of windows), with the machine and NeuroKit2's version.

Example (from the repository root):
    python analysis/time_indices.py --bids data/ds005385 --n-recordings 2
"""

import argparse
import datetime
import functools
import inspect
import platform
import re
import time
from pathlib import Path

import neurokit2 as nk
import pandas as pd

import make_features as mf


@functools.cache
def index_name(code):
    """Name of an index (or function with several outputs) of complexity_by_length(), from the
    line that defines its lambda ('"<name>": lambda ...'), so that the indices are timed as they
    are computed there."""
    line = inspect.getsourcelines(code)[0][0]
    return re.search(r'"(\w+)":\s*lambda', line).group(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--bids", type=Path, required=True, help="Local copy of the dataset (BIDS root).")
    parser.add_argument("--n-recordings", type=int, default=2, help="Number of recordings timed (the first ones).")
    parser.add_argument("--out", type=Path, default=None, help="Output file (default: data/features/<dataset>/timing.csv).")
    args = parser.parse_args()

    # Only the chosen length and dimension, with the tolerance complexity_by_length() uses there
    settings, by_length = mf.PARAMS["complexity"], mf.PARAMS["by_length"]
    length, m = settings["window_length"], settings["dimension"]
    tolerance = by_length["tolerances"][m][by_length["lengths"].index(length)]
    by_length.update(lengths=[length], dimensions=[m], index_dimensions=[m], tolerances={m: [tolerance]})
    mf.PARAMS["tiers"]["lengths"] = []  # complexity_added() also computes the indices without dimension at these

    times = []  # (index, seconds), for the windows of the chosen length
    index_value = mf.index_value

    def timed(function, *args):
        start = time.perf_counter()
        value = index_value(function, *args)
        times.append((index_name(function.__code__), time.perf_counter() - start))
        return value

    mf.index_value = timed

    # The functions with several outputs (e.g., RQA) are timed once per call, under their name
    # (e.g., "RQAE"), which their outputs share in 3_structure.qmd
    index_values = mf.index_values

    def timed_values(function, outputs, *args):
        start = time.perf_counter()
        values = index_values(function, outputs, *args)
        times.append((index_name(function.__code__), time.perf_counter() - start))
        return values

    mf.index_values = timed_values

    recordings = mf.find_local_recordings(args.bids)[: args.n_recordings]
    for recording in recordings:
        entities = mf.parse_entities(recording["path"])
        raw, reference = mf.load_raw(recording["path"], args.bids, entities.get("task"))
        epochs, _ = mf.preprocess(raw, reference)
        start = len(times)
        referenced = mf.rereference(epochs, "average")
        mf.complexity_by_length(referenced)
        mf.complexity_added(referenced)  # The indices added on 2026-11-05 (MFDFA again, timed with the other call)
        # The indices added on 2026-11-25 (FuzzyEn with n = 2 and the width of its tier, as the tier functions compute
        # it: the length of the windows must be that of a tier)
        mf.complexity_in_windows(referenced, {length: [(m, None)]}, indices=mf.fuzzy_rcmse_indices())
        # fLZc and LZs (the shuffled reference of LZs is cached across windows, as when the features are computed)
        mf.complexity_in_windows(referenced, {length: []}, indices=mf.lz_indices())
        print(f"{recording['name']}: {len(times) - start} index values timed", flush=True)

    df = pd.DataFrame(times, columns=["index", "seconds"])
    out = (
        df.groupby("index", sort=False)["seconds"]
        .agg(
            time_ms=lambda x: 1000 * x.median(),
            iqr_ms=lambda x: 1000 * (x.quantile(0.75) - x.quantile(0.25)),
            n_windows="size",
        )
        .reset_index()
    )
    out["window_length"], out["dimension"] = length, m
    out["machine"] = f"{platform.node()} ({platform.processor()})"
    out["neurokit2"], out["date"] = nk.__version__, datetime.date.today().isoformat()
    path = args.out or mf.DATA / "features" / args.bids.name / "timing.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False)
    print(out[["index", "time_ms", "iqr_ms", "n_windows"]].round(3).to_string(index=False))
    print(f"Saved to {path}")


if __name__ == "__main__":
    main()
