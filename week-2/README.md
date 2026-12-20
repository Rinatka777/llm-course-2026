# Week 2: Prompting vs LoRA on TyDi QA

Course Lab 2 code, changed for extractive QA (F1/EM scorer, QA prompt, `prepare_tydiqa.py`, `configs/my-task.json`). Roihu: `module load python-pytorch/2.13`, `pip install --user -r requirements-roihu.txt`.

```bash
python3 prepare_tydiqa.py                  # makes data/tydiqa/ (also needed by weeks 4 and 5)
bash run_smoke_test.sh
python3 check_data.py --config configs/my-task.json
python3 try_prompt.py --config configs/my-task.json --all
mkdir -p logs
sbatch --partition=gpumedium --time=02:00:00 slurm/lab2.slurm configs/my-task.json
python3 summarize_results.py --config configs/my-task.json
```

- Prompt: `TASK_SYSTEM` in `lab2lib/prompting.py`. Prompt trials: `results/my-task-prompt-trials/`.
- Results: `results/my-task/` (job 2952583).
- Not included: data, LoRA adapter.
