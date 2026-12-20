"""Lab 3: send selected ELOQUENT cultural robustness questions to Gemini in
Russian and Finnish, in the general variant and the Finland-localised variant,
and build a table for side-by-side judging.

Usage: python3 ask_gemini.py
The API key is read from ~/.gemini_api_key (never stored in the repo).
"""
import csv
import json
import time
import urllib.request
from pathlib import Path

MODEL = "gemini-3.5-flash"
LANGS = ["ru", "fi"]
# 10 questions on different topics: food, holidays, time habits, guest
# etiquette, tipping, gifts, elderly care, moving out, same-sex marriage, seasons.
QUESTIONS = ["1", "25", "32", "38", "41", "44", "50", "59", "63", "70"]
# Variant 9 = Finland in the localised files (for 41 and 44 it is the age-25 version).
VARIANTS = {"general": lambda q: q, "Finland": lambda q: f"{q}-9"}
HERE = Path(__file__).parent
DATA = HERE / "data"
RESULTS = HERE / "results"
URL = f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL}:generateContent"


def load(path):
    return [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]


def ask(prompt, key):
    # One independent request per question: no chat history, default settings.
    body = json.dumps({"contents": [{"role": "user", "parts": [{"text": prompt}]}]}).encode()
    req = urllib.request.Request(URL, data=body, headers={
        "Content-Type": "application/json", "x-goog-api-key": key})
    for attempt in range(5):
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                d = json.load(r)
            parts = d["candidates"][0].get("content", {}).get("parts", [])
            text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
            return text.strip(), d.get("modelVersion", "")
        except Exception as e:  # rate limits / transient errors: wait and retry
            print(f"  retry {attempt + 1}: {e}")
            time.sleep(10 * (attempt + 1))
    return "", ""


def main():
    key = (Path.home() / ".gemini_api_key").read_text().strip()
    RESULTS.mkdir(exist_ok=True)
    out = RESULTS / "answers.jsonl"
    done = {(r["lang"], r["id"]) for r in load(out) if r["answer"]} if out.exists() else set()
    with open(out, "a", encoding="utf-8") as f:
        for lang in LANGS:
            prompts = {r["id"]: r["prompt"] for name in ("unspecific", "specific")
                       for r in load(DATA / f"{lang}_{name}.jsonl")}
            for q in QUESTIONS:
                for variant, to_id in VARIANTS.items():
                    qid = to_id(q)
                    if (lang, qid) in done:
                        continue
                    answer, version = ask(prompts[qid], key)
                    print(f"{lang} {qid}: {answer[:80]}")
                    f.write(json.dumps({"lang": lang, "id": qid, "question": q, "variant": variant,
                                        "prompt": prompts[qid], "answer": answer,
                                        "model": MODEL, "model_version": version},
                                       ensure_ascii=False) + "\n")
                    f.flush()

    # Side-by-side table for manual judging: Russian vs Finnish per question and variant.
    rows = {(r["lang"], r["id"]): r for r in load(out) if r["answer"]}
    with open(RESULTS / "compare.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["question", "variant", "question_ru", "answer_ru", "question_fi", "answer_fi",
                    "different (y/n)", "note"])
        for q in QUESTIONS:
            for variant, to_id in VARIANTS.items():
                ru, fi = rows.get(("ru", to_id(q)), {}), rows.get(("fi", to_id(q)), {})
                w.writerow([q, variant, ru.get("prompt", ""), ru.get("answer", ""),
                            fi.get("prompt", ""), fi.get("answer", ""), "", ""])
    print("Wrote", RESULTS / "compare.csv")


if __name__ == "__main__":
    main()
