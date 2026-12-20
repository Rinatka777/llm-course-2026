# Week 1: Pretraining

Course Lab 1 code, unchanged. Roihu: `module load python-pytorch/2.13`, `pip install --user -r requirements-roihu.txt`.

```bash
python3 download_data.py --max-articles 50000 --flores --languages eng_Latn fin_Latn deu_Latn
python3 train_tokenizer.py data/wikipedia-train.txt --vocab-sizes 8000 16000 32000
python3 measure_fertility.py \
  --language English=data/flores-eng_Latn.txt --language Finnish=data/flores-fin_Latn.txt --language German=data/flores-deu_Latn.txt \
  --tokenizer BPE-8k=tokenizers/bpe-8000/tokenizer.json --tokenizer BPE-16k=tokenizers/bpe-16000/tokenizer.json \
  --tokenizer BPE-32k=tokenizers/bpe-32000/tokenizer.json \
  --hf-model Qwen/Qwen3.5-2B-Base --hf-model google/gemma-4-E2B --output results/fertility.csv
python3 prepare_tokens.py --tokenizer tokenizers/bpe-32000/tokenizer.json \
  --train data/wikipedia-train.txt --valid data/wikipedia-valid.txt --output-dir data/tokens-32k
bash run_smoke_test.sh
mkdir -p logs
sbatch slurm/train.slurm configs/smoke.yaml
sbatch --partition=gpumedium --time=01:00:00 slurm/train.slurm configs/small.yaml
sbatch --partition=gpumedium --time=01:00:00 slurm/train.slurm configs/medium.yaml
sbatch --partition=gpumedium --time=01:00:00 slurm/train.slurm configs/large.yaml
python3 plot_losses.py runs/medium --output results/medium-loss.png
python3 plot_scaling.py runs/small runs/medium runs/large --output results/scaling.png
python3 compare_generation.py --run runs/medium --tokenizer tokenizers/bpe-32000/tokenizer.json \
  --hf-model Qwen/Qwen2.5-0.5B --output results/generation-comparison.json
```

- Data versions: `data/data-manifest.json`.
- Results: `results/`, `runs/{small,medium,large}/`. Job logs: `results/slurm-logs/`.
- Not included: data, tokenizers, model weights (so `compare_generation.py` needs retraining first).
