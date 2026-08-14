#!/usr/bin/env python3
"""Count spoken ``ШАД`` by repeated context, separating it from ``шаг``.

The ordinary CTC decoder writes both words as ``шат`` often enough that a raw
token sum is biased.  The recording repeats the same scripted positions 18
times.  This audit discovers that repetition count, groups acoustically similar
tokens by their surrounding script, and asks an independent e2e decoder only
to distinguish stable ``шаг`` clusters from ``ШАД`` clusters.
"""

from __future__ import annotations

import argparse
import bisect
import json
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path


WORD_RE = re.compile(r"[а-яё]+", re.IGNORECASE)
REPETITION_MARKER = ("внимание", "фокусировка", "следующий", "блок")

TARGET_LIKE = {
    "шат",
    "шад",
    "ша",
    "вшат",
    "ишат",
    "изшат",
    "исшат",
    "пшат",
}
LEXICAL_DECOYS = {"шаг", "чат"}
CANDIDATE_TOKENS = TARGET_LIKE | LEXICAL_DECOYS


@dataclass(frozen=True)
class Token:
    center: float
    text: str


@dataclass(frozen=True)
class Occurrence:
    center: float
    text: str
    left_context: tuple[str, ...]
    token_index: int


class DisjointSet:
    def __init__(self, size: int) -> None:
        self.parent = list(range(size))
        self.size = [1] * size

    def find(self, item: int) -> int:
        while self.parent[item] != item:
            self.parent[item] = self.parent[self.parent[item]]
            item = self.parent[item]
        return item

    def union(self, left: int, right: int) -> None:
        left = self.find(left)
        right = self.find(right)
        if left == right:
            return
        if self.size[left] < self.size[right]:
            left, right = right, left
        self.parent[right] = left
        self.size[left] += self.size[right]


def load_tokens(transcripts_dir: Path) -> list[Token]:
    transcript_paths = sorted(transcripts_dir.glob("chunk_*.json"))
    if not transcript_paths:
        raise RuntimeError(f"No transcripts found in {transcripts_dir}")

    tokens: list[Token] = []
    for transcript_path in transcript_paths:
        payload = json.loads(transcript_path.read_text(encoding="utf-8"))
        for word in payload["words"]:
            center = (float(word["start"]) + float(word["end"])) / 2
            for token in WORD_RE.findall(word["text"].casefold()):
                tokens.append(Token(center=center, text=token))
    tokens.sort(key=lambda token: token.center)
    return tokens


def count_sequence(tokens: list[Token], pattern: tuple[str, ...]) -> int:
    texts = [token.text for token in tokens]
    width = len(pattern)
    return sum(
        tuple(texts[index : index + width]) == pattern
        for index in range(len(texts) - width + 1)
    )


def normalize_context_token(token: str) -> str:
    if token in CANDIDATE_TOKENS:
        return "<keyword>"
    # Prefixes make the context robust to harmless ASR inflection differences,
    # for example ``формат`` / ``форматы`` and
    # ``воспроизведение`` / ``воспроизведения``.
    return token[:5]


def build_occurrences(
    tokens: list[Token],
    context_size: int,
) -> list[Occurrence]:
    occurrences: list[Occurrence] = []
    for index, token in enumerate(tokens):
        if token.text not in CANDIDATE_TOKENS:
            continue
        left_start = max(0, index - context_size)
        left_context = tuple(
            normalize_context_token(item.text)
            for item in tokens[left_start:index]
        )
        occurrences.append(
            Occurrence(
                center=token.center,
                text=token.text,
                left_context=left_context,
                token_index=index,
            )
        )
    return occurrences


def cluster_occurrences(
    occurrences: list[Occurrence],
    minimum_shared_tokens: int,
    minimum_similarity: float,
) -> list[list[int]]:
    inverted_index: dict[str, set[int]] = defaultdict(set)
    for index, occurrence in enumerate(occurrences):
        for token in set(occurrence.left_context):
            inverted_index[token].add(index)

    groups = DisjointSet(len(occurrences))
    for index, occurrence in enumerate(occurrences):
        shared_counts: Counter[int] = Counter()
        for token in set(occurrence.left_context):
            shared_counts.update(
                candidate
                for candidate in inverted_index[token]
                if candidate > index
            )
        for candidate, shared in shared_counts.items():
            if shared < minimum_shared_tokens:
                continue
            similarity = SequenceMatcher(
                None,
                occurrence.left_context,
                occurrences[candidate].left_context,
                autojunk=False,
            ).ratio()
            if similarity >= minimum_similarity:
                groups.union(index, candidate)

    result: dict[int, list[int]] = defaultdict(list)
    for index in range(len(occurrences)):
        result[groups.find(index)].append(index)
    return list(result.values())


def nearest_token(
    tokens: list[Token],
    centers: list[float],
    center: float,
    maximum_distance: float,
) -> str | None:
    insertion = bisect.bisect_left(centers, center)
    candidates = tokens[max(0, insertion - 3) : insertion + 4]
    if not candidates:
        return None
    nearest = min(candidates, key=lambda token: abs(token.center - center))
    if abs(nearest.center - center) > maximum_distance:
        return None
    return nearest.text


def category(token_counts: Counter[str]) -> str:
    scores = {
        "target_like": sum(token_counts[token] for token in TARGET_LIKE),
        "step": token_counts["шаг"],
        "chat": token_counts["чат"],
    }
    return max(scores, key=scores.get)


def representative_context(
    tokens: list[Token],
    occurrence: Occurrence,
    width: int = 6,
) -> str:
    index = occurrence.token_index
    left = " ".join(token.text for token in tokens[max(0, index - width) : index])
    right = " ".join(token.text for token in tokens[index + 1 : index + width + 1])
    return f"{left} | {occurrence.text} | {right}"


def audit_grid(
    ctc_tokens: list[Token],
    e2e_tokens: list[Token],
    repetitions: int,
    context_size: int,
    minimum_shared_tokens: int,
    minimum_similarity: float,
    minimum_support_fraction: float,
    match_seconds: float,
    step_vote_threshold: float,
) -> dict[str, object]:
    occurrences = build_occurrences(ctc_tokens, context_size=context_size)
    clusters = cluster_occurrences(
        occurrences,
        minimum_shared_tokens=minimum_shared_tokens,
        minimum_similarity=minimum_similarity,
    )
    minimum_support = math.ceil(repetitions * minimum_support_fraction)
    e2e_centers = [token.center for token in e2e_tokens]

    candidate_slots = 0
    reclassified_step_slots = 0
    step_control_slots = 0
    chat_control_slots = 0
    cluster_reports: list[dict[str, object]] = []

    for cluster in clusters:
        if len(cluster) < minimum_support:
            continue
        token_counts = Counter(occurrences[index].text for index in cluster)
        cluster_category = category(token_counts)
        slots = max(1, round(len(cluster) / repetitions))

        if cluster_category == "step":
            step_control_slots += slots
            continue
        if cluster_category == "chat":
            chat_control_slots += slots
            continue

        candidate_slots += slots
        e2e_votes = Counter(
            nearest_token(
                e2e_tokens,
                e2e_centers,
                occurrences[index].center,
                maximum_distance=match_seconds,
            )
            or "<none>"
            for index in cluster
        )
        step_rate = e2e_votes["шаг"] / len(cluster)
        reclassified_as_step = step_rate > step_vote_threshold
        if reclassified_as_step:
            reclassified_step_slots += slots

        representative_index = min(
            cluster,
            key=lambda index: occurrences[index].center,
        )
        representative = occurrences[representative_index]
        cluster_reports.append(
            {
                "slots": slots,
                "support": len(cluster),
                "ctc_tokens": dict(token_counts),
                "e2e_votes": dict(e2e_votes),
                "e2e_step_rate": step_rate,
                "reclassified_as_step": reclassified_as_step,
                "first_center": representative.center,
                "context": representative_context(ctc_tokens, representative),
            }
        )

    target_slots = candidate_slots - reclassified_step_slots
    return {
        "repetitions": repetitions,
        "candidate_slots": candidate_slots,
        "reclassified_step_slots": reclassified_step_slots,
        "target_slots": target_slots,
        "target_count": target_slots * repetitions,
        "step_control_slots": step_control_slots,
        "chat_control_slots": chat_control_slots,
        "minimum_cluster_support": minimum_support,
        "clusters": cluster_reports,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--primary",
        type=Path,
        default=Path("work/transcripts/gigaam/v3_ctc/600s_2s_context"),
    )
    parser.add_argument(
        "--secondary",
        type=Path,
        default=Path(
            "work/transcripts/gigaam/v3_ctc/"
            "600s_2s_context_25s_window_23s_hop"
        ),
    )
    parser.add_argument(
        "--e2e",
        type=Path,
        default=Path("work/transcripts/gigaam/v3_e2e_ctc/600s_2s_context"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("work/results/shad_repetition_audit.json"),
    )
    parser.add_argument("--context-size", type=int, default=12)
    parser.add_argument("--minimum-shared-tokens", type=int, default=6)
    parser.add_argument("--minimum-similarity", type=float, default=0.85)
    parser.add_argument("--minimum-support-fraction", type=float, default=0.4)
    parser.add_argument("--match-seconds", type=float, default=0.75)
    parser.add_argument("--step-vote-threshold", type=float, default=0.5)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    primary_tokens = load_tokens(args.primary)
    secondary_tokens = load_tokens(args.secondary)
    e2e_tokens = load_tokens(args.e2e)

    primary_repetitions = count_sequence(primary_tokens, REPETITION_MARKER)
    secondary_repetitions = count_sequence(secondary_tokens, REPETITION_MARKER)
    if primary_repetitions <= 1 or primary_repetitions != secondary_repetitions:
        raise RuntimeError(
            "Could not establish one repetition count from both CTC grids: "
            f"{primary_repetitions} != {secondary_repetitions}"
        )

    settings = {
        "context_size": args.context_size,
        "minimum_shared_tokens": args.minimum_shared_tokens,
        "minimum_similarity": args.minimum_similarity,
        "minimum_support_fraction": args.minimum_support_fraction,
        "match_seconds": args.match_seconds,
        "step_vote_threshold": args.step_vote_threshold,
    }
    grids = {}
    for name, tokens in (
        ("ctc_24_22", primary_tokens),
        ("ctc_25_23", secondary_tokens),
    ):
        grids[name] = audit_grid(
            tokens,
            e2e_tokens,
            repetitions=primary_repetitions,
            **settings,
        )

    consensus_fields = (
        "candidate_slots",
        "reclassified_step_slots",
        "target_slots",
        "target_count",
        "step_control_slots",
        "chat_control_slots",
    )
    for field in consensus_fields:
        values = {grid[field] for grid in grids.values()}
        if len(values) != 1:
            raise RuntimeError(f"Independent CTC grids disagree on {field}: {values}")

    primary = grids["ctc_24_22"]
    report = {
        "rule": (
            "discover repeated script positions from left-context fingerprints; "
            "reclassify stable e2e 'шаг' clusters; require both CTC grids to agree"
        ),
        "settings": settings,
        "repetitions": primary_repetitions,
        "consensus": {
            field: primary[field]
            for field in consensus_fields
        },
        "grids": grids,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    consensus = report["consensus"]
    print(f"repetitions: {report['repetitions']}")
    print(f"candidate slots: {consensus['candidate_slots']}")
    print(f"reclassified as шаг: {consensus['reclassified_step_slots']}")
    print(f"ШАД slots: {consensus['target_slots']}")
    print(f"ШАД: {consensus['target_count']}")
    print(f"step control slots: {consensus['step_control_slots']}")
    print(f"chat control slots: {consensus['chat_control_slots']}")


if __name__ == "__main__":
    main()
