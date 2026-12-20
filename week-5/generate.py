"""Answer the test questions with and without retrieved evidence.

Reuses the Week 2 model backend, prompt, answer parser and scorer unchanged.
- rag: the top reranked passages go into the `context` slot of the locked
  Week 2 zero-shot prompt (same system instruction).
- no-retrieval: the same model and format, question only.
Output: <out>/predictions/{no-retrieval,rag}.jsonl and <out>/prompts.json.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from build_index import HERE, load_config, read_jsonl, split_path

sys.path.insert(0, str(HERE.parent / "week-2"))
from lab2lib.backends import HuggingFaceBackend  # noqa: E402
from lab2lib.evaluation import gold_answers, score_answer  # noqa: E402
from lab2lib.prompting import TASK_SYSTEM, extract_task_label, task_prompt  # noqa: E402

NO_RETRIEVAL_SYSTEM = (
    "Answer the question. The answer is a short span. "
    "End with 'Answer: <answer>'."
)


def no_retrieval_prompt(question: str) -> str:
    # Same layout as lab2lib.prompting.task_prompt, without the Context line.
    return f"Answer this question:\nQuestion: {question}\n\nAnswer:"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(HERE / "configs/rag.json"))
    parser.add_argument("--out", default=str(HERE / "results"))
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    config = load_config(args.config)
    task = config["_task"]
    context_k = int(config["retrieval"]["context_k"])

    out = Path(args.out)
    passages = read_jsonl(out / "index" / "passages.jsonl")
    retrieval = {r["id"]: r for r in read_jsonl(out / "retrieval" / "test.jsonl")}
    questions = read_jsonl(split_path(config, "test"))[: args.limit]

    backend = HuggingFaceBackend(task["models"]["instruct"], "instruct", task["decoding"])
    runs = {"no-retrieval": [], "rag": []}
    try:
        for record in questions:
            top = [c["pid"] for c in retrieval[record["id"]]["reranked"][:context_k]]
            context = "\n\n".join(passages[pid]["text"] for pid in top)
            conditions = {
                "no-retrieval": (no_retrieval_prompt(record["question"]), NO_RETRIEVAL_SYSTEM),
                "rag": (
                    task_prompt({"context": context, "question": record["question"]}, []),
                    TASK_SYSTEM,
                ),
            }
            for name, (prompt, system) in conditions.items():
                raw = backend._generate(prompt, system)
                prediction = extract_task_label(raw)
                exact, f1 = score_answer(prediction, record)
                runs[name].append(
                    {
                        "id": record["id"],
                        "gold": gold_answers(record),
                        "prediction": prediction,
                        "correct": exact,
                        "f1": f1,
                        "context_pids": top if name == "rag" else [],
                        "raw_output": raw,
                        "prompt": prompt,
                    }
                )
        metadata = backend.metadata()
    finally:
        backend.close()

    (out / "predictions").mkdir(parents=True, exist_ok=True)
    for name, rows in runs.items():
        with (out / "predictions" / f"{name}.jsonl").open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
        f1 = sum(r["f1"] for r in rows) / len(rows)
        em = sum(r["correct"] for r in rows) / len(rows)
        print(f"{name}: F1 {f1:.4f}  EM {em:.4f}  n={len(rows)}")
    prompts = {
        "rag": {
            "system": TASK_SYSTEM,
            "user_template": task_prompt({"context": "{context}", "question": "{question}"}, []),
            "context": f"top {context_k} reranked passages, joined by a blank line",
        },
        "no-retrieval": {
            "system": NO_RETRIEVAL_SYSTEM,
            "user_template": no_retrieval_prompt("{question}"),
        },
        "model": metadata,
        "decoding": task["decoding"],
    }
    (out / "prompts.json").write_text(json.dumps(prompts, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    sys.exit(main())
