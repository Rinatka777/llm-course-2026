"""Dense retrieval and cross-encoder reranking for every test question.

Uses the course's vector search (util/vector_search_utils.py) for the dense
step. Output: <out>/retrieval/test.jsonl with the dense and the reranked
candidate lists and the rank of the gold passage in each.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from sentence_transformers import CrossEncoder, SentenceTransformer

from build_index import HERE, load_config, read_jsonl, split_path
from util.vector_search_utils import retrieve_relevant_resources


def rank_of(pid: int, ranked: list[int]) -> int | None:
    return ranked.index(pid) + 1 if pid in ranked else None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(HERE / "configs/rag.json"))
    parser.add_argument("--out", default=str(HERE / "results"))
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    config = load_config(args.config)
    k = int(config["retrieval"]["dense_k"])

    index_dir = Path(args.out) / "index"
    passages = read_jsonl(index_dir / "passages.jsonl")
    pid_of_text = {p["text"]: p["pid"] for p in passages}
    index_texts = [f"{p['title']}\n{p['text']}" for p in passages]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    embeddings = torch.from_numpy(np.load(index_dir / "embeddings.npy")).to(device)

    spec = config["embedding_model"]
    embedder = SentenceTransformer(spec["id"], revision=spec["revision"], device=device)
    rspec = config["reranker"]
    reranker = CrossEncoder(rspec["id"], revision=rspec["revision"], device=device)

    questions = read_jsonl(split_path(config, "test"))[: args.limit]
    rows = []
    for record in questions:
        scores, indices = retrieve_relevant_resources(
            query=record["question"],
            embeddings=embeddings,
            model=embedder,
            st=None,
            n_resources_to_return=k,
            print_time=False,
        )
        dense = [int(i) for i in indices.tolist()]
        rerank_scores = reranker.predict(
            [(record["question"], index_texts[pid]) for pid in dense],
            show_progress_bar=False,
        )
        order = sorted(range(len(dense)), key=lambda i: -float(rerank_scores[i]))
        reranked = [dense[i] for i in order]
        gold_pid = pid_of_text[record["context"]]
        rows.append(
            {
                "id": record["id"],
                "question": record["question"],
                "gold_pid": gold_pid,
                "gold_title": record["title"],
                "dense": [
                    {"pid": pid, "score": round(float(s), 4)}
                    for pid, s in zip(dense, scores.tolist())
                ],
                "reranked": [
                    {"pid": dense[i], "score": round(float(rerank_scores[i]), 4)}
                    for i in order
                ],
                "gold_rank_dense": rank_of(gold_pid, dense),
                "gold_rank_reranked": rank_of(gold_pid, reranked),
            }
        )

    path = Path(args.out) / "retrieval" / "test.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    for name in ("dense", "reranked"):
        found = [r[f"gold_rank_{name}"] for r in rows]
        recall = {
            at: sum(rank is not None and rank <= at for rank in found) / len(rows)
            for at in config["retrieval"]["recall_at"]
        }
        print(name, "recall@k:", json.dumps(recall))


if __name__ == "__main__":
    sys.exit(main())
