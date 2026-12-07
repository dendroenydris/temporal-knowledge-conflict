#!/usr/bin/env bash
#SBATCH --job-name=temporal-study
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
exec python -m src.run "$@"
