from __future__ import annotations

import hashlib
import json
import random
import urllib.request
from pathlib import Path

from transformers import AutoTokenizer

from common import extract_final_answer, parallel_format_errors, to_sequential


ROOT = Path(__file__).resolve().parent
CONFIG = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
RAW_PATH = ROOT / "cache/raw/parallel-r1-cold-start-filter.json"
SYSTEM_PROMPT = "Solve the math problem carefully. End with `Final Answer: <number>`."


def download_if_needed() -> None:
    if RAW_PATH.exists() and RAW_PATH.stat().st_size > 1_000_000:
        return
    RAW_PATH.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(CONFIG["dataset_url"]) as response:
        RAW_PATH.write_bytes(response.read())


def messages(problem: str, answer: str) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": problem.strip()},
        {"role": "assistant", "content": answer.strip()},
    ]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def main() -> None:
    download_if_needed()
    raw_bytes = RAW_PATH.read_bytes()
    source_rows = json.loads(raw_bytes)
    tokenizer = AutoTokenizer.from_pretrained(CONFIG["model"])
    candidates: list[dict] = []

    for item in source_rows:
        target = item["output"].strip()
        answer = extract_final_answer(target)
        if answer is None or parallel_format_errors(target):
            continue
        chat = messages(item["problem"], target)
        token_ids = tokenizer.apply_chat_template(chat, tokenize=True)
        if len(token_ids) > CONFIG["max_seq_length"]:
            continue
        candidates.append({
            "source_index": item["index"],
            "problem": item["problem"].strip(),
            "parallel_output": target,
            "sequential_output": to_sequential(target),
            "answer": answer,
            "tokens_parallel": len(token_ids),
        })

    rng = random.Random(CONFIG["seed"])
    rng.shuffle(candidates)
    wanted = CONFIG["train_samples"] + CONFIG["valid_samples"] + CONFIG["test_samples"]
    if len(candidates) < wanted:
        raise RuntimeError(f"Подходящих примеров {len(candidates)}, требуется {wanted}")
    chosen = candidates[:wanted]
    boundaries = {
        "train": (0, CONFIG["train_samples"]),
        "valid": (CONFIG["train_samples"], CONFIG["train_samples"] + CONFIG["valid_samples"]),
        "test": (CONFIG["train_samples"] + CONFIG["valid_samples"], wanted),
    }

    for variant, output_key in (("parallel", "parallel_output"), ("sequential", "sequential_output")):
        for split, (start, end) in boundaries.items():
            rows = [{"messages": messages(row["problem"], row[output_key])} for row in chosen[start:end]]
            write_jsonl(ROOT / f"cache/data_{variant}/{split}.jsonl", rows)

    test_start, test_end = boundaries["test"]
    eval_rows = [
        {
            "id": f"gsm8k-filter-{row['source_index']}",
            "source_index": row["source_index"],
            "problem": row["problem"],
            "answer": row["answer"],
        }
        for row in chosen[test_start:test_end]
    ]
    (ROOT / "cache/eval_set.json").write_text(json.dumps(eval_rows, ensure_ascii=False, indent=2), encoding="utf-8")

    manifest = {
        "experiment_id": CONFIG["experiment_id"],
        "source_url": CONFIG["dataset_url"],
        "source_sha256": hashlib.sha256(raw_bytes).hexdigest(),
        "source_rows": len(source_rows),
        "eligible_rows": len(candidates),
        "selected_rows": wanted,
        "split_sizes": {name: end - start for name, (start, end) in boundaries.items()},
        "selection_seed": CONFIG["seed"],
        "max_seq_length": CONFIG["max_seq_length"],
        "selected_source_indices": [row["source_index"] for row in chosen],
        "note": "Одинаковые задачи и разбиение используются для parallel SFT и sequential SFT control.",
    }
    (ROOT / "cache/data_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({key: manifest[key] for key in ("source_rows", "eligible_rows", "selected_rows", "split_sizes")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
