#!/bin/bash
# The job that reran only the two evaluations at 48 tokens (job 4165845,
# 20 December 2026). Submit from week-4/: sbatch slurm/rescore48.slurm
# The CSC_ENV_INIT_NON_INTERACTIVE line loads the module system when sbatch
# is called from a non-interactive ssh command.
#SBATCH --job-name=lab4-rescore48
#SBATCH --account=project_2021893
#SBATCH --partition=gputest
#SBATCH --gres=gpu:gh200:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=00:15:00
#SBATCH --output=results/batch/rescore-48-%j.out
export CSC_ENV_INIT_NON_INTERACTIVE=yes; source /etc/profile.d/zz-csc-env.sh
set -euo pipefail
export HF_HOME=/scratch/project_2021893/$USER/hf
module purge && module load python-pytorch/2.13
python3 -c "import torch, transformers; print(\"torch\", torch.__version__, \"| transformers\", transformers.__version__)" | tee results/batch/versions.txt
python3 score_task.py --backend hf --task-config ../week-2/configs/my-task.json --output-dir results/batch/hf
(module purge; module load python-vllm; python3 -c "import vllm; print(\"vllm\", vllm.__version__)") 2>/dev/null | grep ^vllm | tee -a results/batch/versions.txt
trap "bash scripts/stop_server.sh >/dev/null 2>&1 || true" EXIT
bash scripts/start_server.sh
python3 score_task.py --backend server --task-config ../week-2/configs/my-task.json --output-dir results/batch/vllm
bash scripts/stop_server.sh
python3 summarize_results.py results/batch
python3 show_differences.py results/batch/hf results/batch/vllm
