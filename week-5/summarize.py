"""Summary table and retrieval-vs-generation breakdown.

Reads the retrieval results and both prediction files, plus the Week 2
gold-passage run (instruct, zero-shot, test) as the upper bound.
Output: <out>/summary.json and <out>/summary.md.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from build_index import HERE, load_config, read_jsonl

sys.path.insert(0, str(HERE.parent / "week-2"))
from lab2lib.evaluation import normalize_answer  # noqa: E402

ORACLE = HERE.parent / "week-2/results/my-task/predictions/instruct-zero.jsonl"


def stats(rows: list[dict]) -> dict:
    n = len(rows)
    if n == 0:
        return {"n": 0}
    return {
        "n": n,
        "f1": sum(r["f1"] for r in rows) / n,
        "em": sum(r["correct"] for r in rows) / n,
        "f1_zero": sum(r["f1"] == 0 for r in rows),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(HERE / "configs/rag.json"))
    parser.add_argument("--out", default=str(HERE / "results"))
    args = parser.parse_args()
    config = load_config(args.config)
    out = Path(args.out)
    context_k = int(config["retrieval"]["context_k"])

    passages = read_jsonl(out / "index" / "passages.jsonl")
    retrieval = {r["id"]: r for r in read_jsonl(out / "retrieval" / "test.jsonl")}
    base = {r["id"]: r for r in read_jsonl(out / "predictions" / "no-retrieval.jsonl")}
    rag = {r["id"]: r for r in read_jsonl(out / "predictions" / "rag.jsonl")}
    oracle = {r["id"]: r for r in read_jsonl(ORACLE)}
    ids = list(rag)

    recall = {}
    for name in ("dense", "reranked"):
        recall[name] = {
            str(at): sum(
                (rank := retrieval[i][f"gold_rank_{name}"]) is not None and rank <= at
                for i in ids
            ) / len(ids)
            for at in config["retrieval"]["recall_at"]
        }

    per_question = []
    for i in ids:
        row = rag[i]
        context = " ".join(passages[pid]["text"] for pid in row["context_pids"])
        padded = f" {normalize_answer(context)} "
        rank = retrieval[i]["gold_rank_reranked"]
        per_question.append(
            {
                "id": i,
                "gold_rank_dense": retrieval[i]["gold_rank_dense"],
                "gold_rank_reranked": rank,
                "hit": rank is not None and rank <= context_k,
                "answer_in_context": any(
                    f" {normalize_answer(g)} " in padded for g in row["gold"] if normalize_answer(g)
                ),
                "f1": row["f1"],
                "correct": row["correct"],
                "f1_no_retrieval": base[i]["f1"],
                "f1_gold_passage": oracle[i]["f1"],
            }
        )
    with (out / "per_question.jsonl").open("w", encoding="utf-8") as handle:
        for q in per_question:
            handle.write(json.dumps(q) + "\n")

    def subset(pred):
        return [q for q in per_question if pred(q)]

    oracle_rows = [oracle[i] for i in ids]
    breakdown = {
        "hit": stats(subset(lambda q: q["hit"])),
        "miss": stats(subset(lambda q: not q["hit"])),
        "miss_answer_in_context": stats(
            subset(lambda q: not q["hit"] and q["answer_in_context"])
        ),
        "miss_answer_not_in_context": stats(
            subset(lambda q: not q["hit"] and not q["answer_in_context"])
        ),
    }
    for pos in range(1, context_k + 1):
        breakdown[f"gold_at_position_{pos}"] = stats(
            subset(lambda q, p=pos: q["gold_rank_reranked"] == p)
        )
    hits = subset(lambda q: q["hit"])
    breakdown["hit_gold_passage_f1"] = (
        sum(q["f1_gold_passage"] for q in hits) / len(hits) if hits else None
    )
    comparison = {
        "rag_better": sum(q["f1"] > q["f1_no_retrieval"] for q in per_question),
        "rag_worse": sum(q["f1"] < q["f1_no_retrieval"] for q in per_question),
        "same": sum(q["f1"] == q["f1_no_retrieval"] for q in per_question),
    }
    summary = {
        "n": len(ids),
        "context_k": context_k,
        "conditions": {
            "no-retrieval": stats(list(base.values())),
            "rag": stats(list(rag.values())),
            "gold-passage (Week 2, instruct zero-shot)": stats(oracle_rows),
        },
        "recall": recall,
        "rag_breakdown": breakdown,
        "rag_vs_no_retrieval": comparison,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    lines = [
        f"Test questions: {len(ids)}; passages in the prompt: top {context_k} after reranking",
        "",
        "| Condition | F1 | EM | F1 = 0 |",
        "|---|---:|---:|---:|",
    ]
    for name, s in summary["conditions"].items():
        lines.append(f"| {name} | {100*s['f1']:.1f} | {100*s['em']:.1f} | {s['f1_zero']} |")
    lines += ["", "| Recall@k | " + " | ".join(recall["dense"]) + " |",
              "|---|" + "---:|" * len(recall["dense"])]
    for name in ("dense", "reranked"):
        lines.append(f"| {name} | " + " | ".join(f"{100*v:.1f}" for v in recall[name].values()) + " |")
    lines += ["", "| RAG subset | n | F1 | EM | F1 = 0 |", "|---|---:|---:|---:|---:|"]
    for name, s in breakdown.items():
        if isinstance(s, dict) and s.get("n"):
            lines.append(f"| {name} | {s['n']} | {100*s['f1']:.1f} | {100*s['em']:.1f} | {s['f1_zero']} |")
    lines += ["", f"RAG vs no retrieval (per question F1): {json.dumps(comparison)}"]
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    sys.exit(main())
