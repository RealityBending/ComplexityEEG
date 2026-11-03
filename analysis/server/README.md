# Feature extraction on Artemis

Runs [`make_features.py`](../make_features.py) on Artemis, the Sussex HPC. Cluster-level instructions (VPN, SSH alias, partitions, quotas, known traps) are in the lab HPC hub ([RealityBending/Lab](https://github.com/RealityBending/Lab/tree/main/hpc)); this folder only holds what is specific to this project. The driver is a bash script: on Windows, run it with `bash analysis/server/hpc <command>` from the repository root, with the VPN connected.

## First time on an account

```bash
bash analysis/server/hpc check     # VPN + SSH
bash analysis/server/hpc setup     # project directories
bash analysis/server/hpc push      # scripts (repeat after every change)
bash analysis/server/hpc install   # Python venv on a compute node (a few minutes)
bash analysis/server/hpc smoke     # 1 participant, own output directory
```

A second account sets `CEEG_HPC_USER=<username>` in `analysis/server/hpc.local` (gitignored).

## A run

```bash
bash analysis/server/hpc push
bash analysis/server/hpc run --dataset ds005385 --n-subjects 10 --session ses-1
bash analysis/server/hpc progress   # last line of each log
bash analysis/server/hpc pull ds005385
```

`run` submits an array job (one shard of the recordings per task, `--shard i/N`) and a job that combines the shards once they are done. Its shape comes from `CEEG_SHARDS` (tasks, default 10), `CEEG_CPUS` (recordings in parallel per task, default 4), `CEEG_MEM_PER_CPU` (4G) and `CEEG_PARTITION` (`general`), e.g. `CEEG_SHARDS=50 CEEG_CPUS=8 bash analysis/server/hpc run --dataset ds005385`. The output goes to `data/features/<dataset>/` on the cluster unless `CEEG_OUT` is set, which is needed after changing `PARAMS` (the driver refuses `--overwrite`, which would delete the other shards' results). `pull <name> <local name>` brings such a run back under another local name, e.g., `pull ds005385_fixeddelay ds005385` into the folder the report reads.

## Measurements

| date | run | recordings | shape | wall time | notes |
| --- | --- | --- | --- | --- | --- |
| 2026-11-01 | smoke (sub-001, ses-1), all features | 4 | 2 tasks × 2 CPUs, `short`, `rtx-00` | 8.2 min + 25 s combine | ~7.8 min of CPU per recording; MaxRSS < 1 GB per task |
| 2026-11-01 | pilot (10 participants, ses-1), all features | 40 | 10 tasks × 4 CPUs (2G each), `general`, `rtx-00/01` | 8.8 min + 38 s combine | 7.4–8.3 min per task (one wave); MaxRSS ≤ 1.8 GB per task; none failed |
| 2026-11-01 | pilot, `delay_curve` only (other features cached) | 40 | 10 tasks × 4 CPUs, `general` | 5.3 min + 56 s combine | none failed |
| 2026-11-01 | pilot, all features (incl. `delay_curve`), fixed dimension delay, new output dir | 40 | 10 tasks × 4 CPUs, `general` | 12.9 min + 34 s combine | 10.5–12.9 min per task; none failed |
| 2026-11-02 | 40 participants (ses-1), estimates in a few windows off; the 10 pilot participants from the cache (only `embedding_features()` recomputed) | 160 | 40 tasks × 4 CPUs, `general`, `artemis-a40*` | 62 min + 3 min combine | 48–62 min per task (one wave), i.e. about 1 h of CPU per new recording with everything; MaxRSS ≤ 1.8 GB per task; none failed |
| 2026-11-03 | 40 participants, dimension and tolerance in all windows: `embedding_features()` and `embedding_by_length()` in two passes run in parallel (`--features`), then a final combine (`CEEG_AFTER`) | 160 | 2 × 40 tasks × 4 CPUs, `general`, `artemis-a40*` and `artemis-cpu-01` | 2.5 h (both passes) + 3.5 min combine | `embedding_features()` 33–69 min per task (median 40), `embedding_by_length()` 45 min–2.4 h (median 1.4 h, slowest with 23 tasks on `artemis-a40-10`); none failed |

The logs end with a harmless `ChildProcessError: [Errno 10] No child processes` traceback ("Exception ignored in ResourceTracker"): Python 3.13's multiprocessing failing to clean up after joblib at exit. `./hpc progress` ignores it.
