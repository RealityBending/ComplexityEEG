#!/bin/bash
#SBATCH --job-name=ceeg_summarise
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem-per-cpu=8G
#SBATCH --partition=general
#SBATCH --output=summarise_%j.out
#SBATCH --error=summarise_%j.err
#SBATCH --mail-type=END,FAIL

# Summary of the epoch-level file of a run (analysis/summarise_windows.py) into features_windows.csv.gz,
# which `./hpc pull` brings back instead of the epoch-level file (it stays on the cluster). `./hpc run`
# and `./hpc passes` submit it after their combine job, and `./hpc summarise` alone.
#   CEEG_OUT    output directory of the run (default: data/features/ds005385)

PROJECT_DIR="${CEEG_USERS_DIR:-$SLURM_SUBMIT_DIR}"
cd "$PROJECT_DIR" || exit 1
echo "Running on $(hostname) at $(date '+%F %T')"

[ -n "${LMOD_CMD:-}" ] || [ ! -f /etc/profile.d/lmod.sh ] || . /etc/profile.d/lmod.sh
module use "${CEEG_EB_MODULES:-/mnt/shared/easybuild/modules/all}"
module load "${CEEG_PY_MODULE:-Python/3.13.5-GCCcore-14.3.0}"
. "${CEEG_VENV:-$PROJECT_DIR/venv}/bin/activate" || exit 1

python -u analysis/summarise_windows.py "${CEEG_OUT:-data/features/ds005385}"
status=$?
echo "FINISHED at $(date '+%F %T') with status $status"
exit $status
