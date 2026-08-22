from __future__ import annotations

import math
import re
from collections.abc import Iterable


FINAL_ANSWER_RE = re.compile(r"(?:Final Answer:|####)\s*([-+]?[0-9][0-9,]*(?:\.[0-9]+)?)", re.I)
TAG_RE = re.compile(r"</?(?:Parallel|Path|Summary)>")
PARALLEL_BLOCK_RE = re.compile(r"<Parallel>(.*?)</Parallel>", re.S)
PATH_RE = re.compile(r"<Path>(.*?)</Path>", re.S)
SUMMARY_RE = re.compile(r"<Summary>(.*?)</Summary>", re.S)


def normalize_answer(value: str | None) -> str | None:
    if value is None:
        return None
    value = value.strip().replace(",", "").replace("$", "")
    try:
        number = float(value)
    except ValueError:
        return value.lower()
    if math.isfinite(number) and number.is_integer():
        return str(int(number))
    return f"{number:.10f}".rstrip("0").rstrip(".")


def extract_final_answer(text: str) -> str | None:
    matches = FINAL_ANSWER_RE.findall(text)
    return normalize_answer(matches[-1]) if matches else None


def parallel_format_errors(text: str) -> list[str]:
    tokens = TAG_RE.findall(text)
    stack: list[str] = []
    path_counts: list[int] = []
    summary_expected = False
    summary_count = 0
    parallel_count = 0
    errors: list[str] = []

    for index, token in enumerate(tokens):
        if token == "<Parallel>":
            if stack:
                errors.append(f"вложенный Parallel у токена {index}")
            stack.append("Parallel")
            path_counts.append(0)
            parallel_count += 1
            summary_expected = False
        elif token == "<Path>":
            if not stack or stack[-1] != "Parallel":
                errors.append(f"Path вне Parallel у токена {index}")
            stack.append("Path")
        elif token == "</Path>":
            if not stack or stack[-1] != "Path":
                errors.append(f"лишний /Path у токена {index}")
            else:
                stack.pop()
                if path_counts:
                    path_counts[-1] += 1
        elif token == "</Parallel>":
            if not stack or stack[-1] != "Parallel":
                errors.append(f"лишний /Parallel у токена {index}")
            else:
                stack.pop()
                count = path_counts.pop()
                if count < 2:
                    errors.append(f"в Parallel только {count} ветвь")
                summary_expected = True
        elif token == "<Summary>":
            if stack:
                errors.append(f"Summary внутри незакрытого блока у токена {index}")
            if not summary_expected:
                errors.append(f"Summary не сразу после Parallel у токена {index}")
            stack.append("Summary")
            summary_expected = False
            summary_count += 1
        elif token == "</Summary>":
            if not stack or stack[-1] != "Summary":
                errors.append(f"лишний /Summary у токена {index}")
            else:
                stack.pop()

    if stack:
        errors.append(f"незакрытые блоки: {stack}")
    if summary_expected:
        errors.append("после Parallel нет Summary")
    if parallel_count == 0:
        errors.append("нет Parallel")
    if summary_count != parallel_count:
        errors.append(f"Parallel={parallel_count}, Summary={summary_count}")
    return errors


def to_sequential(text: str) -> str:
    def keep_first_path(match: re.Match[str]) -> str:
        paths = PATH_RE.findall(match.group(1))
        return paths[0].strip() if paths else TAG_RE.sub("", match.group(1)).strip()

    text = PARALLEL_BLOCK_RE.sub(keep_first_path, text)
    text = SUMMARY_RE.sub(lambda match: match.group(1).strip(), text)
    text = TAG_RE.sub("", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def branch_diversity(text: str) -> float:
    paths = PATH_RE.findall(text)
    if len(paths) < 2:
        return 0.0
    token_sets = [set(re.findall(r"[A-Za-z0-9]+", path.lower())) for path in paths]
    values: list[float] = []
    for left_index in range(len(token_sets)):
        for right_index in range(left_index + 1, len(token_sets)):
            left, right = token_sets[left_index], token_sets[right_index]
            union = left | right
            values.append(1.0 - (len(left & right) / len(union) if union else 1.0))
    return sum(values) / len(values) if values else 0.0


def mean(values: Iterable[float]) -> float:
    values = list(values)
    return sum(values) / len(values) if values else 0.0
