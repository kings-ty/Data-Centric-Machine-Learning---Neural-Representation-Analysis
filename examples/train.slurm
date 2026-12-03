#!/usr/bin/env bash
#SBATCH --job-name=openimages-ft
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=16G
#SBATCH --time=04:00:00
set -euo pipefail
python -m engine.train --config "${1:?supply a YAML config}" "${@:2}"
