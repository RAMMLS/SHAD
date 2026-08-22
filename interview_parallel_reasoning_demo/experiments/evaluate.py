from __future__ import annotations

import argparse
import json
import platform
import re
import shutil
import tempfile
import time
from pathlib import Path

import mlx.core as mx
import psutil
from mlx_lm import load, stream_generate
from mlx_lm.sample_utils import make_sampler

from common import branch_diversity, extract_final_answer, mean, parallel_format_errors


ROOT = Path(__file__).resolve().parent
CONFIG = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
PATH_RE = re.compile(r"<Path>(.*?)</Path>", re.S)


def resolve_adapter(adapter_dir: Path | None, checkpoint: Path | None, stack: list[tempfile.TemporaryDirectory]) -> str | None:
    if checkpoint is None:
        return str(adapter_dir) if adapter_dir else None
    if adapter_dir is None:
        raise ValueError("Для checkpoint нужен adapter-dir с adapter_config.json")
    temp = tempfile.TemporaryDirectory(prefix="parallel-r1-adapter-")
    stack.append(temp)
    target = Path(temp.name)
    shutil.copy2(adapter_dir / "adapter_config.json", target / "adapter_config.json")
    shutil.copy2(checkpoint, target / "adapters.safetensors")
    return str(target)


def generate_one(model, tokenizer, problem: str) -> tuple[str, dict]:
    messages = [
        {"role": "system", "content": "Solve the math problem carefully. End with `Final Answer: <number>`."},
        {"role": "user", "content": problem},
    ]
    prompt = tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
    started = time.perf_counter()
    parts: list[str] = []
    final_response = None
    for response in stream_generate(
        model,
        tokenizer,
        prompt=prompt,
        max_tokens=CONFIG["generation_max_tokens"],
        sampler=make_sampler(temp=0.0),
    ):
        parts.append(response.text)
        final_response = response
    latency = time.perf_counter() - started
    if final_response is None:
        raise RuntimeError("Модель не вернула ни одного токена")
    return "".join(parts), {
        "latency_seconds": latency,
        "prompt_tokens": final_response.prompt_tokens,
        "output_tokens": final_response.generation_tokens,
        "prompt_tokens_per_second": final_response.prompt_tps,
        "generation_tokens_per_second": final_response.generation_tps,
        "peak_memory_gb": final_response.peak_memory,
        "finish_reason": final_response.finish_reason,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", required=True, choices=["base", "sequential_sft", "parallel_sft"])
    parser.add_argument("--step", required=True, type=int)
    parser.add_argument("--adapter-dir", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    temp_dirs: list[tempfile.TemporaryDirectory] = []
    adapter_path = resolve_adapter(args.adapter_dir, args.checkpoint, temp_dirs)
    model, tokenizer = load(CONFIG["model"], adapter_path=adapter_path)
    eval_rows = json.loads((ROOT / "cache/eval_set.json").read_text(encoding="utf-8"))
    observations: list[dict] = []

    for order, item in enumerate(eval_rows, start=1):
        text, performance = generate_one(model, tokenizer, item["problem"])
        prediction = extract_final_answer(text)
        correct = prediction == item["answer"]
        errors = parallel_format_errors(text)
        paths = PATH_RE.findall(text)
        valid_parallel = not errors
        observations.append({
            "experiment_id": CONFIG["experiment_id"],
            "variant": args.variant,
            "step": args.step,
            "sample_order": order,
            "sample_id": item["id"],
            "ground_truth": item["answer"],
            "prediction": prediction,
            "exact_match": int(correct),
            "parallel_used": int("<Parallel>" in text),
            "valid_parallel_structure": int(valid_parallel),
            "path_count": len(paths),
            "summary_present": int("<Summary>" in text and "</Summary>" in text),
            "branch_diversity": branch_diversity(text),
            "accuracy_reward": 1.0 if correct else -1.0,
            "alternating_parallel_reward": 1.2 if correct and valid_parallel else 1.0 if correct else -1.0,
            "format_error_count": len(errors),
            "output_preview": text[:500],
            **performance,
        })
        print(f"[{order:02d}/{len(eval_rows)}] {item['id']} exact={int(correct)} parallel={int(valid_parallel)} tokens={performance['output_tokens']}", flush=True)

    summary = {
        "experiment_id": CONFIG["experiment_id"],
        "source_type": "local_real_run",
        "variant": args.variant,
        "step": args.step,
        "model": CONFIG["model"],
        "test_samples": len(observations),
        "exact_match": mean(row["exact_match"] for row in observations),
        "parallel_usage_rate": mean(row["parallel_used"] for row in observations),
        "valid_parallel_structure_rate": mean(row["valid_parallel_structure"] for row in observations),
        "average_path_count": mean(row["path_count"] for row in observations),
        "average_branch_diversity": mean(row["branch_diversity"] for row in observations),
        "average_accuracy_reward": mean(row["accuracy_reward"] for row in observations),
        "average_alternating_parallel_reward": mean(row["alternating_parallel_reward"] for row in observations),
        "average_latency_seconds": mean(row["latency_seconds"] for row in observations),
        "average_output_tokens": mean(row["output_tokens"] for row in observations),
        "average_generation_tokens_per_second": mean(row["generation_tokens_per_second"] for row in observations),
        "peak_memory_gb": max(row["peak_memory_gb"] for row in observations),
        "environment": {
            "platform": platform.platform(),
            "processor": platform.processor() or "Apple M3",
            "memory_gb": round(psutil.virtual_memory().total / 1024**3, 2),
            "mlx_version": mx.__version__,
        },
        "observations": observations,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({key: summary[key] for key in ("variant", "step", "exact_match", "parallel_usage_rate", "valid_parallel_structure_rate", "average_latency_seconds")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
