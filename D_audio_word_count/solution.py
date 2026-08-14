#!/usr/bin/env python3
"""Transcribe the long recording and count the six exact Russian word forms."""

from __future__ import annotations

import argparse
import json
import math
import re
import subprocess
import time
from collections import Counter
from pathlib import Path


TARGETS = {
    "Яндекс": "яндекс",
    "ШАД": "шад",
    "Сириус": "сириус",
    "Нейросеть": "нейросеть",
    "Сложно": "сложно",
    "Интересно": "интересно",
}
WORD_RE = re.compile(r"[а-яё]+", re.IGNORECASE)


def run(command: list[str]) -> None:
    subprocess.run(command, check=True)


def duration_seconds(audio_path: Path) -> float:
    completed = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(audio_path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    return float(completed.stdout.strip())


def split_audio(audio_path: Path, chunks_dir: Path, chunk_seconds: int) -> list[Path]:
    """Split without re-encoding so a restart does not require the 30 h source again."""
    chunks_dir.mkdir(parents=True, exist_ok=True)
    duration = duration_seconds(audio_path)
    chunk_count = math.ceil(duration / chunk_seconds)
    chunks = []
    for index in range(chunk_count):
        chunk_path = chunks_dir / f"chunk_{index:03d}.opus"
        chunks.append(chunk_path)
        if chunk_path.exists() and chunk_path.stat().st_size > 0:
            continue
        start = index * chunk_seconds
        run(
            [
                "ffmpeg",
                "-hide_banner",
                "-loglevel",
                "error",
                "-ss",
                str(start),
                "-t",
                str(chunk_seconds),
                "-i",
                str(audio_path),
                "-map",
                "0:a:0",
                "-c:a",
                "copy",
                "-y",
                str(chunk_path),
            ]
        )
        print(f"prepared {index + 1}/{chunk_count}: {chunk_path.name}", flush=True)
    return chunks


def json_default(value: object) -> object:
    item = getattr(value, "item", None)
    if callable(item):
        return item()
    raise TypeError(f"Cannot serialize {type(value).__name__}")


def transcribe_chunks(chunks: list[Path], output_dir: Path, model: str) -> None:
    import mlx_whisper

    output_dir.mkdir(parents=True, exist_ok=True)
    total = len(chunks)
    for index, chunk_path in enumerate(chunks):
        output_path = output_dir / f"{chunk_path.stem}.json"
        if output_path.exists() and output_path.stat().st_size > 0:
            print(f"cached {index + 1}/{total}: {chunk_path.name}", flush=True)
            continue
        started = time.monotonic()
        result = mlx_whisper.transcribe(
            str(chunk_path),
            path_or_hf_repo=model,
            language="ru",
            task="transcribe",
            temperature=0.0,
            condition_on_previous_text=False,
            word_timestamps=False,
            verbose=False,
        )
        temporary_path = output_path.with_suffix(".json.tmp")
        temporary_path.write_text(
            json.dumps(result, ensure_ascii=False, default=json_default),
            encoding="utf-8",
        )
        temporary_path.replace(output_path)
        elapsed = time.monotonic() - started
        print(
            f"transcribed {index + 1}/{total}: {chunk_path.name} in {elapsed:.1f} s",
            flush=True,
        )


def edit_distance(left: str, right: str) -> int:
    previous = list(range(len(right) + 1))
    for left_index, left_char in enumerate(left, start=1):
        current = [left_index]
        for right_index, right_char in enumerate(right, start=1):
            current.append(
                min(
                    current[-1] + 1,
                    previous[right_index] + 1,
                    previous[right_index - 1] + (left_char != right_char),
                )
            )
        previous = current
    return previous[-1]


def count_words(transcripts_dir: Path, result_path: Path) -> dict[str, object]:
    transcript_paths = sorted(transcripts_dir.glob("chunk_*.json"))
    if not transcript_paths:
        raise RuntimeError(f"No transcripts found in {transcripts_dir}")

    total_tokens: Counter[str] = Counter()
    per_chunk: dict[str, dict[str, int]] = {}
    for transcript_path in transcript_paths:
        result = json.loads(transcript_path.read_text(encoding="utf-8"))
        tokens = [token.casefold() for token in WORD_RE.findall(result["text"])]
        token_counts = Counter(tokens)
        total_tokens.update(token_counts)
        per_chunk[transcript_path.stem] = {
            display: token_counts[normalized]
            for display, normalized in TARGETS.items()
        }

    counts = {
        display: total_tokens[normalized]
        for display, normalized in TARGETS.items()
    }
    near_variants: dict[str, dict[str, int]] = {}
    for display, normalized in TARGETS.items():
        variants = {
            token: frequency
            for token, frequency in total_tokens.items()
            if token != normalized
            and abs(len(token) - len(normalized)) <= 1
            and edit_distance(token, normalized) <= 1
        }
        near_variants[display] = dict(
            sorted(variants.items(), key=lambda item: (-item[1], item[0]))
        )

    report: dict[str, object] = {
        "counting_rule": "case-insensitive exact Cyrillic word forms",
        "transcript_files": len(transcript_paths),
        "counts": counts,
        "near_variants_for_audit_only": near_variants,
        "per_chunk": per_chunk,
    }
    result_path.parent.mkdir(parents=True, exist_ok=True)
    result_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    for display, count in counts.items():
        print(f"{display}: {count}")
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--audio",
        type=Path,
        default=Path("work/input/D_audio.opus"),
    )
    parser.add_argument(
        "--model",
        default="mlx-community/whisper-large-v3-turbo-q4",
    )
    parser.add_argument("--chunk-seconds", type=int, default=3600)
    parser.add_argument("--skip-transcription", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    work_dir = Path("work")
    run_name = f"{args.chunk_seconds}s"
    chunks = split_audio(
        args.audio,
        work_dir / "chunks" / run_name,
        args.chunk_seconds,
    )
    transcripts_dir = work_dir / "transcripts" / "whisper" / run_name
    if not args.skip_transcription:
        transcribe_chunks(chunks, transcripts_dir, args.model)
    count_words(
        transcripts_dir,
        work_dir / "results" / f"whisper_counts_{run_name}.json",
    )


if __name__ == "__main__":
    main()
