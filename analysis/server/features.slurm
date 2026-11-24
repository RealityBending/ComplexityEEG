#!/bin/bash
#SBATCH --job-name=ceeg_features
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=2G
#SBATCH --partition=general
#SBATCH --output=features_%A_%a.out
#SBATCH --error=features_%A_%a.err
#SBATCH --mail-type=END,FAIL

# Feature extraction (analysis/make_features.py) on Artemis. In an array job, each task
# processes one shard of the recordings (--shard <task>/<count>) and caches its results.
# Without --array, the same script combines the cached results into features.csv & co.
# (and processes any recording that a shard did not). `./hpc run` submits both, the
# combine job after the array. No --time: the job gets the partition's maximum.
#
# The driver passes everything through sbatch --export; submitted by hand from the
# project directory, the defaults below apply:
#   CEEG_ARGS   arguments of make_features.py (default: --dataset ds005385)
#   CEEG_OUT    output directory (default: data/features/<dataset>)
#   CEEG_EPOCHS cache of the clean epochs (--epochs-cache; default: none)

PROJECT_DIR="${CEEG_USERS_DIR:-$SLURM_SUBMIT_DIR}"
cd "$PROJECT_DIR" || exit 1
echo "Running on $(hostname) at $(date '+%F %T')"

# 'module' is undefined in batch shells, and compute nodes cannot see the EasyBuild tree
# unless told (see the lab HPC hub, toolchain.md#modules)
[ -n "${LMOD_CMD:-}" ] || [ ! -f /etc/profile.d/lmod.sh ] || . /etc/profile.d/lmod.sh
module use "${CEEG_EB_MODULES:-/mnt/shared/easybuild/modules/all}"
module load "${CEEG_PY_MODULE:-Python/3.13.5-GCCcore-14.3.0}"
. "${CEEG_VENV:-$PROJECT_DIR/venv}/bin/activate" || exit 1

# One thread per worker: the parallelism is across recordings (--n-jobs)
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

shard=()
if [ -n "${SLURM_ARRAY_TASK_ID:-}" ]; then
  shard=(--shard "$((SLURM_ARRAY_TASK_ID - SLURM_ARRAY_TASK_MIN))/${SLURM_ARRAY_TASK_COUNT}")
fi
out=()
[ -z "${CEEG_OUT:-}" ] || out=(--out "$CEEG_OUT")
epochs=()
[ -z "${CEEG_EPOCHS:-}" ] || epochs=(--epochs-cache "$CEEG_EPOCHS")

# shellcheck disable=SC2086  # CEEG_ARGS is a list of arguments
python -u analysis/make_features.py ${CEEG_ARGS:---dataset ds005385} "${out[@]}" "${epochs[@]}" "${shard[@]}" --n-jobs "${SLURM_CPUS_PER_TASK:-1}"
status=$?                       # propagate Python's exit status (sacct shows failures)
# (A 'ChildProcessError: [Errno 10] No child processes' at exit is harmless: Python 3.13's
# multiprocessing resource tracker, used by joblib, failing to clean up after itself.)
echo "FINISHED at $(date '+%F %T') with status $status"
exit $status
