#!/usr/bin/env python3
"""Compare two complete CTC window grids and build an auditable union."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from solution import TARGETS, WORD_RE
from solution_gigaam import AUDITED_ASR_ALIASES, OVERLAP_DUPLICATE_SECONDS


PASS_MATCH_SECONDS = 0.3


def load_events(
    transcripts_dir: Path,
) -> tuple[
    dict[str, list[dict[str, object]]],
    list[tuple[float, str]],
    int,
]:
    events = {normalized: [] for normalized in TARGETS.values()}
    all_words: list[tuple[float, str]] = []
    transcript_paths = sorted(transcripts_dir.glob("chunk_*.json"))
    if not transcript_paths:
        raise RuntimeError(f"No transcripts found in {transcripts_dir}")

    for transcript_path in transcript_paths:
        payload = json.loads(transcript_path.read_text(encoding="utf-8"))
        chunk_rows: list[tuple[float, str]] = []
        for word in payload["words"]:
            center = (word["start"] + word["end"]) / 2
            for token in WORD_RE.findall(word["text"]):
                chunk_rows.append((center, token.casefold()))
        all_words.extend(chunk_rows)

        for index, (center, token) in enumerate(chunk_rows):
            for normalized, aliases in AUDITED_ASR_ALIASES.items():
                if token in aliases:
                    events[normalized].append(
                        {
                            "center": center,
                            "token": token,
                            "chunk": transcript_path.stem,
                        }
                    )
            if (
                token == "интерес"
                and index + 2 < len(chunk_rows)
                and chunk_rows[index + 1][1] == "интересно"
                and chunk_rows[index + 2][1] in {"да", "та"}
            ):
                events["интересно"].append(
                    {
                        "center": center,
                        "token": "интерес [context-audited]",
                        "chunk": transcript_path.stem,
                    }
                )

    for normalized, target_events in events.items():
        target_events.sort(key=lambda event: float(event["center"]))
        deduplicated = []
        for event in target_events:
            if (
                deduplicated
                and float(event["center"])
                - float(deduplicated[-1]["center"])
                < OVERLAP_DUPLICATE_SECONDS
            ):
                continue
            deduplicated.append(event)
        events[normalized] = deduplicated

    all_words.sort()
    return events, all_words, len(transcript_paths)


def nearby_text(words: list[tuple[float, str]], center: float) -> str:
    return " ".join(token for time, token in words if abs(time - center) <= 2.5)


def compare_target(
    primary: list[dict[str, object]],
    secondary: list[dict[str, object]],
) -> tuple[int, list[dict[str, object]], list[dict[str, object]]]:
    primary_only = []
    secondary_only = []
    matched = 0
    primary_index = 0
    secondary_index = 0
    while primary_index < len(primary) and secondary_index < len(secondary):
        primary_center = float(primary[primary_index]["center"])
        secondary_center = float(secondary[secondary_index]["center"])
        difference = primary_center - secondary_center
        if abs(difference) <= PASS_MATCH_SECONDS:
            matched += 1
            primary_index += 1
            secondary_index += 1
        elif difference < 0:
            primary_only.append(primary[primary_index])
            primary_index += 1
        else:
            secondary_only.append(secondary[secondary_index])
            secondary_index += 1
    primary_only.extend(primary[primary_index:])
    secondary_only.extend(secondary[secondary_index:])
    return matched, primary_only, secondary_only


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("primary", type=Path)
    parser.add_argument("secondary", type=Path)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("work/results/gigaam_ctc_consensus.json"),
    )
    args = parser.parse_args()

    primary_events, primary_words, primary_files = load_events(args.primary)
    secondary_events, secondary_words, secondary_files = load_events(args.secondary)
    if primary_files != secondary_files:
        raise RuntimeError(
            "Passes are incomplete or cover different ranges: "
            f"{primary_files} != {secondary_files} transcript files"
        )
    report = {
        "rule": (
            "union of two CTC window grids after audited ASR corrections; "
            "single-pass events require context audit"
        ),
        "match_seconds": PASS_MATCH_SECONDS,
        "counts": {},
        "differences_for_context_audit": {},
    }

    for display, normalized in TARGETS.items():
        matched, primary_only, secondary_only = compare_target(
            primary_events[normalized],
            secondary_events[normalized],
        )
        for event in primary_only:
            center = float(event["center"])
            event["primary_context"] = nearby_text(primary_words, center)
            event["secondary_context"] = nearby_text(secondary_words, center)
        for event in secondary_only:
            center = float(event["center"])
            event["primary_context"] = nearby_text(primary_words, center)
            event["secondary_context"] = nearby_text(secondary_words, center)

        report["counts"][display] = {
            "primary": len(primary_events[normalized]),
            "secondary": len(secondary_events[normalized]),
            "audited_union": matched + len(primary_only) + len(secondary_only),
        }
        report["differences_for_context_audit"][display] = {
            "primary_only": primary_only,
            "secondary_only": secondary_only,
        }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    for display, counts in report["counts"].items():
        print(f"{display}: {counts['audited_union']}")


if __name__ == "__main__":
    main()
