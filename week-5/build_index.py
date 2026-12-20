"""Build the passage collection and its dense index.

Every unique TyDi QA passage from train, dev and test is one document. The
passages are short (median 85 words), so they are not chunked further.
Output: <out>/index/passages.jsonl, embeddings.npy and index_info.json.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

HERE = Path(__file__).resolve().parent


def load_config(path: str) -> dict:
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    task_path = (Path(path).resolve().parent.parent / config["task_config"]).resolve()
    config["_task_path"] = str(task_path)
    config["_task"] = json.loads(task_path.read_text(encoding="utf-8"))
    return config


def split_path(config: dict, split: str) -> Path:
    week2 = Path(config["_task_path"]).parent.parent
    return week2 / config["_task"]["data"][split]


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(HERE / "configs/rag.json"))
    parser.add_argument("--out", default=str(HERE / "results"))
    args = parser.parse_args()
    config = load_config(args.config)

    passages: list[dict] = []
    seen: dict[str, int] = {}
    for split in config["collection"]["splits"]:
        for record in read_jsonl(split_path(config, split)):
            if record["context"] in seen:
                continue
            seen[record["context"]] = len(passages)
            passages.append(
                {
                    "pid": len(passages),
                    "title": record["title"],
                    "text": record["context"],
                    "source_split": split,
                }
            )

    spec = config["embedding_model"]
    model = SentenceTransformer(spec["id"], revision=spec["revision"])
    index_texts = [f"{p['title']}\n{p['text']}" for p in passages]
    token_counts = [len(model.tokenizer(text)["input_ids"]) for text in index_texts]
    embeddings = model.encode(
        index_texts,
        batch_size=int(spec["batch_size"]),
        normalize_embeddings=True,
        show_progress_bar=False,
        convert_to_numpy=True,
    ).astype(np.float32)

    index_dir = Path(args.out) / "index"
    index_dir.mkdir(parents=True, exist_ok=True)
    with (index_dir / "passages.jsonl").open("w", encoding="utf-8") as handle:
        for passage in passages:
            handle.write(json.dumps(passage, ensure_ascii=False) + "\n")
    np.save(index_dir / "embeddings.npy", embeddings)
    info = {
        "passages": len(passages),
        "by_split": {
            split: sum(p["source_split"] == split for p in passages)
            for split in config["collection"]["splits"]
        },
        "embedding_dim": int(embeddings.shape[1]),
        "max_seq_length": int(model.max_seq_length),
        "truncated_passages": sum(n > model.max_seq_length for n in token_counts),
        "median_tokens": int(np.median(token_counts)),
        "embedding_model": spec,
    }
    (index_dir / "index_info.json").write_text(json.dumps(info, indent=2) + "\n")
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    sys.exit(main())
