# Week 5: RAG on TyDi QA

Needs `../week-2/` next to this folder. Roihu: `module load python-pytorch/2.13`.

1. Download the retrieval models on the login node:

```bash
HF_HOME=~/hf-lab5 python3 -c "
from huggingface_hub import snapshot_download
for m, r in [('sentence-transformers/all-mpnet-base-v2', 'e8c3b32edf5434bc2275fc9bab85f82640a19130'),
             ('cross-encoder/ms-marco-MiniLM-L6-v2', '233902d25c440f23af6f7d6e94d2946bac0bee0a')]:
    snapshot_download(m, revision=r, allow_patterns=['*.json', '*.txt', '*.safetensors'])
"
```

2. Run:

```bash
mkdir -p logs
sbatch --partition=gputest --time=00:15:00 slurm/lab5.slurm results/smoke 5   # smoke run
sbatch slurm/lab5.slurm                                                       # all 440
```

- Settings: `configs/rag.json`. Results: `results/` (job 4149165), logs in `results/logs/`.
- Not included: `results/index/` passages and embeddings (`build_index.py` rebuilds them).
