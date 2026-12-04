#!/bin/bash
#SBATCH --job-name=lorentzian
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:4
#SBATCH --output=lorentzian_%j.log

set -euo pipefail
mode=${1:?Pass steady_g, kneep_single, kneep_g, kneep_l, sigma_distance or video}
shift
case "$mode" in
    steady_g|kneep_single|kneep_g|kneep_l|sigma_distance|video) ;;
    *) echo "Unknown Lorentzian experiment: $mode" >&2; exit 2 ;;
esac
root=${KNEEP_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}
if [[ ! -f "$root/scripts/lorentzian_${mode}.py" && -f "$root/lorentzian_${mode}.py" ]]; then
    root="$root/.."
fi
cd "$root"
python=${KNEEP_PYTHON:-/pds/pds0/idh1203/anaconda3/envs/kneep/bin/python}
if [[ -z "${KNEEP_PYTHON:-}" && ! -x "$python" ]]; then
    python=/pds/pds0/home/idh1203/anaconda3/envs/kneep/bin/python
fi
export MPLBACKEND=Agg OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
# Slurm controls which physical GPUs this single task can see.
srun --ntasks=1 bash -c '
    set -euo pipefail
    python=$1; mode=$2; shift 2
    prefix=$("$python" -c "import sys; print(sys.prefix)")
    if [[ -r "$prefix/lib/libstdc++.so.6" ]]; then
        export LD_LIBRARY_PATH="$prefix/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    fi
    for arg in "$@"; do
        if [[ "$mode" != video && ( "$arg" == --plot || "$arg" == --plot-only ) ]]; then
            exec "$python" -u "scripts/lorentzian_${mode}.py" "$@"
        fi
    done
    n=$("$python" -c "import torch; print(torch.cuda.device_count())")
    if (( n == 0 )); then echo "No CUDA devices visible in Slurm step" >&2; exit 1; fi
    gpu_args=(--num-gpus "$n")
    if [[ "$mode" == video ]]; then gpu_args=(); fi
    exec "$python" -u "scripts/lorentzian_${mode}.py" --device cuda:0 "${gpu_args[@]}" "$@"
' bash "$python" "$mode" "$@"
