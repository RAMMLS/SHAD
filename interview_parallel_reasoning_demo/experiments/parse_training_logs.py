from __future__ import annotations

import argparse
import json
import re
from pathlib import Path


TRAIN_RE = re.compile(
    r"Iter\s+(?P<step>\d+):\s+Train loss\s+(?P<loss>[0-9.]+),\s+Learning Rate\s+(?P<lr>[0-9.eE+-]+),\s+It/sec\s+(?P<ips>[0-9.]+),\s+Tokens/sec\s+(?P<tps>[0-9.]+),\s+Trained Tokens\s+(?P<tokens>\d+),\s+Peak mem\s+(?P<mem>[0-9.]+)\s+GB"
)
VAL_RE = re.compile(r"Iter\s+(?P<step>\d+):\s+Val loss\s+(?P<loss>[0-9.]+)")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", required=True)
    parser.add_argument("--log", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    rows: dict[int, dict] = {}
    for line in args.log.read_text(encoding="utf-8", errors="replace").splitlines():
        if match := TRAIN_RE.search(line):
            values = match.groupdict()
            step = int(values["step"])
            rows.setdefault(step, {"variant": args.variant, "step": step}).update({
                "train_loss": float(values["loss"]),
                "learning_rate": float(values["lr"]),
                "iterations_per_second": float(values["ips"]),
                "training_tokens_per_second": float(values["tps"]),
                "trained_tokens": int(values["tokens"]),
                "training_peak_memory_gb": float(values["mem"]),
            })
        if match := VAL_RE.search(line):
            step = int(match.group("step"))
            rows.setdefault(step, {"variant": args.variant, "step": step})["validation_loss"] = float(match.group("loss"))

    parsed = [rows[key] for key in sorted(rows)]
    if not parsed:
        raise RuntimeError(f"В {args.log} не найдены строки метрик MLX-LM")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(parsed, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"variant": args.variant, "points": len(parsed), "last_step": parsed[-1]["step"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
