#!/bin/bash
#SBATCH --job-name=lab5-rag
#SBATCH --account=project_2021893
#SBATCH --partition=gpumedium
#SBATCH --nodes=1
#SBATCH --gres=gpu:gh200:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out

# Run from the week-5 folder on roihu-gpu.csc.fi:
#   mkdir -p logs
#   sbatch --partition=gputest --time=00:15:00 slurm/lab5.slurm results/smoke 5   # smoke run
#   sbatch slurm/lab5.slurm                                                       # all 440
# Arguments: [OUTPUT_DIR] [LIMIT]. The index is built from the full collection
# in both cases; LIMIT only limits the number of test questions.

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit this script with sbatch}"

module purge
module load python-pytorch/2.13

# Qwen is read from the project cache (downloaded in Lab 2). The embedding
# model and the reranker live in a small cache in the home folder, so that
# nothing new is written to the shared project scratch.
QWEN_HF_HOME="/scratch/project_2021893/${USER}/hf"
RETRIEVAL_HF_HOME="${HOME}/hf-lab5"
export HF_HUB_OFFLINE=1   # all models were downloaded on the login node

OUT="${1:-results}"
LIMIT=()
if [[ -n "${2:-}" ]]; then LIMIT=(--limit "$2"); fi

echo "=== 1. Index ===";      time env HF_HOME="$RETRIEVAL_HF_HOME" python3 build_index.py --out "$OUT"
echo "=== 2. Retrieve ===";   time env HF_HOME="$RETRIEVAL_HF_HOME" python3 retrieve.py --out "$OUT" "${LIMIT[@]}"
echo "=== 3. Generate ===";   time env HF_HOME="$QWEN_HF_HOME" python3 generate.py --out "$OUT" "${LIMIT[@]}"
echo "=== 4. Summary ===";    python3 summarize.py --out "$OUT"
