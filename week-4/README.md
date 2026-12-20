# Week 4: Hugging Face vs vLLM

Course Lab 4 code, changed for the Week 2 QA task. Needs `../week-2/` next to this folder.

```bash
bash run_smoke_test.sh ../week-2/configs/my-task.json        # laptop, no GPU
mkdir -p logs
sbatch slurm/lab4.slurm ../week-2/configs/my-task.json hf    # Roihu
sbatch slurm/lab4.slurm ../week-2/configs/my-task.json vllm
sbatch slurm/rescore48.slurm                                 # evaluation only
python3 scripts/weights_by_part.py <model.safetensors> > results/batch/weights-by-part.txt
```

- Results: `results/batch/`. Speed: jobs 3361270, 3361271. Evaluation: job 4165845 (replaces the evaluation lines in the November logs).
- Versions: `results/batch/versions.txt`. Smoke test: `results/smoke-test.log`.
