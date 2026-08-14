#!/usr/bin/env python3
"""Primary solution: batched GigaAM-v3 with overlap-safe word ownership."""

from __future__ import annotations

import argparse
import gc
import json
import math
import subprocess
import time
import urllib.parse
import urllib.request
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from solution import TARGETS, WORD_RE, duration_seconds, edit_distance, json_default


DEFAULT_PUBLIC_URL = "https://disk.yandex.ru/d/j7G87QbN_fa3JQ"


@dataclass(frozen=True)
class ChunkSpec:
    index: int
    path: Path
    core_start: float
    core_end: float
    physical_start: float


def download_public_file(public_url: str, target: Path) -> None:
    if target.exists() and target.stat().st_size > 0:
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    query = urllib.parse.urlencode({"public_key": public_url})
    api_url = f"https://cloud-api.yandex.net/v1/disk/public/resources/download?{query}"
    with urllib.request.urlopen(api_url) as response:
        download_url = json.load(response)["href"]
    temporary_path = target.with_suffix(target.suffix + ".tmp")
    with (
        urllib.request.urlopen(download_url) as source,
        temporary_path.open("wb") as output,
    ):
        while block := source.read(1024 * 1024):
            output.write(block)
    temporary_path.replace(target)


def prepare_overlap_chunks(
    audio_path: Path,
    chunks_dir: Path,
    chunk_seconds: int,
    context_seconds: float,
) -> list[ChunkSpec]:
    """Add context around chunk boundaries; ownership removes the duplicates later."""
    duration = duration_seconds(audio_path)
    chunk_count = math.ceil(duration / chunk_seconds)
    chunks_dir.mkdir(parents=True, exist_ok=True)
    specs = []
    for index in range(chunk_count):
        core_start = index * chunk_seconds
        core_end = min(duration, (index + 1) * chunk_seconds)
        physical_start = max(0.0, core_start - context_seconds)
        physical_end = min(duration, core_end + context_seconds)
        # Matroska accepts the source codec unchanged (Opus for the contest file,
        # PCM for small local tests), so chunking stays fast and lossless.
        chunk_path = chunks_dir / f"chunk_{index:03d}.mka"
        specs.append(
            ChunkSpec(
                index=index,
                path=chunk_path,
                core_start=core_start,
                core_end=core_end,
                physical_start=physical_start,
            )
        )
        if chunk_path.exists() and chunk_path.stat().st_size > 0:
            continue
        subprocess.run(
            [
                "ffmpeg",
                "-hide_banner",
                "-loglevel",
                "error",
                "-ss",
                str(physical_start),
                "-t",
                str(physical_end - physical_start),
                "-i",
                str(audio_path),
                "-map",
                "0:a:0",
                "-c:a",
                "copy",
                "-y",
                str(chunk_path),
            ],
            check=True,
        )
        print(f"prepared {index + 1}/{chunk_count}: {chunk_path.name}", flush=True)
    return specs


def choose_device(requested: str) -> str:
    import torch

    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def release_device_cache(device: str) -> None:
    import torch

    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()
    elif device == "mps":
        torch.mps.empty_cache()


def transcribe_chunk(
    model,
    spec: ChunkSpec,
    batch_size: int,
    window_seconds: float,
    hop_seconds: float,
) -> list[dict[str, object]]:
    import gigaam
    import torch
    from gigaam.utils import AudioDataset
    from torch.utils.data import DataLoader

    sample_rate = 16_000
    audio = gigaam.load_audio(str(spec.path))
    audio_duration = audio.numel() / sample_rate
    window_samples = round(window_seconds * sample_rate)
    hop_samples = round(hop_seconds * sample_rate)
    starts_samples = list(range(0, audio.numel(), hop_samples))
    starts = [start / sample_rate for start in starts_samples]
    windows = [
        audio[start : min(audio.numel(), start + window_samples)]
        for start in starts_samples
    ]
    dataset = AudioDataset(windows, tokenizer=None)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=AudioDataset.collate,
        num_workers=0,
    )

    accepted_words: list[dict[str, object]] = []
    window_index = 0
    overlap = window_seconds - hop_seconds
    if overlap <= 0:
        raise ValueError("window_seconds must be greater than hop_seconds")

    with torch.inference_mode():
        for wav_pad, wav_lens in loader:
            wav_pad = wav_pad.to(model._device).to(model._dtype)
            wav_lens = wav_lens.to(model._device)
            encoded, encoded_len = model.forward(wav_pad, wav_lens)
            decoded = model._decode(
                encoded,
                encoded_len,
                wav_lens,
                word_timestamps=True,
            )
            for _, words in decoded:
                window_start = starts[window_index]
                local_core_start = (
                    0.0 if window_index == 0 else window_start + overlap / 2
                )
                local_core_end = (
                    audio_duration
                    if window_index == len(starts) - 1
                    else starts[window_index + 1] + overlap / 2
                )
                for word in words or []:
                    local_start = window_start + word.start
                    local_end = window_start + word.end
                    local_center = (local_start + local_end) / 2
                    global_start = spec.physical_start + local_start
                    global_end = spec.physical_start + local_end
                    global_center = (global_start + global_end) / 2
                    if not (local_core_start <= local_center < local_core_end):
                        continue
                    if not (spec.core_start <= global_center < spec.core_end):
                        continue
                    accepted_words.append(
                        {
                            "text": word.text,
                            "start": round(global_start, 3),
                            "end": round(global_end, 3),
                        }
                    )
                window_index += 1

    if window_index != len(starts):
        raise RuntimeError(f"Decoded {window_index} of {len(starts)} windows")
    return accepted_words


def transcribe_all(
    specs: list[ChunkSpec],
    output_dir: Path,
    model_name: str,
    model_dir: Path,
    device: str,
    batch_size: int,
    window_seconds: float,
    hop_seconds: float,
    limit_chunks: int | None,
) -> None:
    import gigaam

    output_dir.mkdir(parents=True, exist_ok=True)
    model = gigaam.load_model(
        model_name,
        device=device,
        fp16_encoder=device != "cpu",
        use_flash=False,
        download_root=str(model_dir),
    )
    selected_specs = specs if limit_chunks is None else specs[:limit_chunks]
    for position, spec in enumerate(selected_specs, start=1):
        output_path = output_dir / f"chunk_{spec.index:03d}.json"
        if output_path.exists() and output_path.stat().st_size > 0:
            print(f"cached {position}/{len(selected_specs)}: {spec.path.name}", flush=True)
            continue
        started = time.monotonic()
        words = transcribe_chunk(
            model,
            spec,
            batch_size=batch_size,
            window_seconds=window_seconds,
            hop_seconds=hop_seconds,
        )
        payload = {
            "chunk_index": spec.index,
            "core_start": spec.core_start,
            "core_end": spec.core_end,
            "words": words,
        }
        temporary_path = output_path.with_suffix(".json.tmp")
        temporary_path.write_text(
            json.dumps(payload, ensure_ascii=False, default=json_default),
            encoding="utf-8",
        )
        temporary_path.replace(output_path)
        release_device_cache(device)
        print(
            f"transcribed {position}/{len(selected_specs)}: "
            f"{spec.path.name}, {len(words)} words, "
            f"{time.monotonic() - started:.1f} s",
            flush=True,
        )


def aggregate_counts(
    transcripts_dir: Path,
    result_path: Path,
    model_name: str,
) -> dict[str, object]:
    transcript_paths = sorted(transcripts_dir.glob("chunk_*.json"))
    if not transcript_paths:
        raise RuntimeError(f"No transcripts found in {transcripts_dir}")

    total_tokens: Counter[str] = Counter()
    per_chunk: dict[str, dict[str, int]] = {}
    for transcript_path in transcript_paths:
        payload = json.loads(transcript_path.read_text(encoding="utf-8"))
        chunk_tokens: Counter[str] = Counter()
        for word in payload["words"]:
            tokens = [token.casefold() for token in WORD_RE.findall(word["text"])]
            chunk_tokens.update(tokens)
        total_tokens.update(chunk_tokens)
        per_chunk[transcript_path.stem] = {
            display: chunk_tokens[normalized]
            for display, normalized in TARGETS.items()
        }

    counts = {
        display: total_tokens[normalized]
        for display, normalized in TARGETS.items()
    }
    near_variants = {}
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
        "model": model_name,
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
    parser.add_argument("--audio", type=Path, default=Path("work/input/D_audio.opus"))
    parser.add_argument("--public-url", default=DEFAULT_PUBLIC_URL)
    parser.add_argument("--model-name", default="v3_rnnt", choices=["v3_rnnt", "v3_ctc"])
    parser.add_argument("--model-dir", type=Path, default=Path("work/models/gigaam"))
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"])
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--chunk-seconds", type=int, default=3600)
    parser.add_argument("--context-seconds", type=float, default=2.0)
    parser.add_argument("--window-seconds", type=float, default=24.0)
    parser.add_argument("--hop-seconds", type=float, default=22.0)
    parser.add_argument("--limit-chunks", type=int)
    parser.add_argument("--skip-transcription", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    download_public_file(args.public_url, args.audio)
    device = choose_device(args.device)
    batch_size = args.batch_size or {"cuda": 16, "mps": 8, "cpu": 2}[device]
    run_name = f"{args.chunk_seconds}s_{args.context_seconds:g}s_context"
    chunks_dir = Path("work/chunks_overlap") / run_name
    specs = prepare_overlap_chunks(
        args.audio,
        chunks_dir,
        chunk_seconds=args.chunk_seconds,
        context_seconds=args.context_seconds,
    )
    transcripts_dir = Path("work/transcripts/gigaam") / args.model_name / run_name
    if not args.skip_transcription:
        transcribe_all(
            specs,
            transcripts_dir,
            model_name=args.model_name,
            model_dir=args.model_dir,
            device=device,
            batch_size=batch_size,
            window_seconds=args.window_seconds,
            hop_seconds=args.hop_seconds,
            limit_chunks=args.limit_chunks,
        )
    aggregate_counts(
        transcripts_dir,
        Path("work/results") / f"gigaam_counts_{args.model_name}.json",
        model_name=args.model_name,
    )


if __name__ == "__main__":
    main()
