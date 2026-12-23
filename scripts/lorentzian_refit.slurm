#!/bin/bash
#SBATCH --job-name=kneep-refit
#SBATCH --nodelist=gpu2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:4
#SBATCH --time=72:00:00
#SBATCH --output=kneep_refit_%j.log

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
export MPLBACKEND=Agg OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export MPLCONFIGDIR="${SLURM_TMPDIR:-/tmp}/kneep-mpl-$SLURM_JOB_ID"
export XDG_CACHE_HOME="$MPLCONFIGDIR/cache"
mkdir -p "$XDG_CACHE_HOME"
python=${KNEEP_PYTHON:-/pds/pds0/home/idh1203/anaconda3/envs/kneep/bin/python}
prefix=${python%/bin/python}
if [[ -r "$prefix/lib/libstdc++.so.6" ]]; then
    export LD_PRELOAD="$prefix/lib/libstdc++.so.6${LD_PRELOAD:+:$LD_PRELOAD}"
fi
echo "$(date) refit on $(hostname)"
srun --ntasks=1 flock -n "$PWD/.kneep_refit.lock" "$python" -u scripts/lorentzian_refit.py "$@"
