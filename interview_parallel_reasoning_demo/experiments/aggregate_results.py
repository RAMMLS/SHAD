from __future__ import annotations

import csv
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
PUBLIC = ROOT.parent / "public/data"


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    config = load(ROOT / "config.json")
    manifest = load(ROOT / "cache/data_manifest.json")
    paper = load(ROOT / "paper_benchmarks.json")
    eval_summaries = [load(path) for path in sorted(RESULTS.glob("eval_*.json"))]
    if not eval_summaries:
        raise RuntimeError("Нет eval_*.json")
    train_history = []
    for path in sorted(RESULTS.glob("training_*.json")):
        train_history.extend(load(path))

    evaluation_history = []
    observations = []
    for summary in eval_summaries:
        evaluation_history.append({key: value for key, value in summary.items() if key not in {"observations", "environment"}})
        observations.extend(summary["observations"])

    evaluation_history.sort(key=lambda row: (row["variant"], row["step"]))
    train_history.sort(key=lambda row: (row["variant"], row["step"]))
    dashboard = {
        "schema_version": 1,
        "generated_at": "2026-08-22",
        "experiment": {
            "id": config["experiment_id"],
            "source_type": "local_real_run",
            "claim": "Уменьшенное воспроизведение cold-start SFT, а не полный GRPO-эксперимент статьи.",
            "model": config["model"],
            "hardware": "Apple M3, 16 GB unified memory",
            "dataset": "Parallel-R1 cold-start-filter",
            "train_samples": config["train_samples"],
            "valid_samples": config["valid_samples"],
            "test_samples": config["test_samples"],
            "seed": config["seed"],
            "max_seq_length": config["max_seq_length"],
            "manifest_sha256": manifest["source_sha256"],
        },
        "training_history": train_history,
        "evaluation_history": evaluation_history,
        "paper_benchmarks": paper,
    }

    PUBLIC.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    rendered = json.dumps(dashboard, ensure_ascii=False, indent=2)
    (RESULTS / "dashboard_data.json").write_text(rendered, encoding="utf-8")
    (PUBLIC / "dashboard_data.json").write_text(rendered, encoding="utf-8")

    with (RESULTS / "evaluation_observations.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(observations[0].keys()))
        writer.writeheader()
        writer.writerows(observations)
    with (RESULTS / "evaluation_history.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(evaluation_history[0].keys()))
        writer.writeheader()
        writer.writerows(evaluation_history)
    if train_history:
        keys = sorted({key for row in train_history for key in row}, key=lambda key: (key not in {"variant", "step"}, key))
        with (RESULTS / "training_history.csv").open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=keys)
            writer.writeheader()
            writer.writerows(train_history)
    print(json.dumps({"evaluation_points": len(evaluation_history), "training_points": len(train_history), "observations": len(observations)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
