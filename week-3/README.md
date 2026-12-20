# Week 3: ELOQUENT cultural robustness

1. Download `ru_unspecific.jsonl`, `ru_specific.jsonl`, `fi_unspecific.jsonl`, `fi_specific.jsonl` from
   https://github.com/eloquent-lab/eloquent-lab.github.io/tree/main/2026archive/task-cultural-robustness/data/ into `data/`.
2. Put a Gemini API key in `~/.gemini_api_key`.
3. `python3 ask_gemini.py`

- Answers: `results/answers.jsonl`. My judgments: `results/compare_judged.csv`.
- The script skips questions already in `answers.jsonl`.
