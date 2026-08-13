from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageOps
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.svm import LinearSVC


TASK_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = TASK_ROOT / "noisy_dogs"
MANIFEST = TASK_ROOT / "work" / "curated_manifest.csv"
FEATURES = TASK_ROOT / "work" / "baseline_semantics.npz"
COPY_GROUPS = TASK_ROOT / "work" / "research" / "all_copy_groups.csv"
OUTPUT = TASK_ROOT / "work" / "research" / "curated_oof_audit.csv"
SEEDS = [20260720, 20260813, 3407]


def best_cut(targets, scores):
    order = np.argsort(scores)
    values = scores[order]
    cuts = (values[:-1] + values[1:]) / 2
    best_score = -1.0
    best_cutoff = 0.0
    for cutoff in cuts:
        score = f1_score(targets, scores > cutoff, average="macro")
        if score > best_score or (score == best_score and abs(cutoff) < abs(best_cutoff)):
            best_score = score
            best_cutoff = cutoff
    return best_score, best_cutoff


def get_oof(features, targets, groups, c, wild_weight, seed):
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    scores = np.zeros(len(targets), dtype=np.float64)
    for train_index, check_index in splitter.split(features, targets, groups):
        head = LinearSVC(
            C=c,
            class_weight={0: 1.0, 1: wild_weight},
            dual="auto",
            max_iter=20_000,
            random_state=seed,
        )
        head.fit(features[train_index], targets[train_index])
        scores[check_index] = head.decision_function(features[check_index])
    score, cutoff = best_cut(targets, scores)
    return scores, cutoff, score


def draw_pages(table):
    tile_w, tile_h, columns, rows = 340, 275, 4, 8
    page_size = columns * rows
    for page_number, start in enumerate(range(0, min(len(table), 160), page_size), 1):
        page = table.iloc[start : start + page_size]
        sheet = Image.new("RGB", (tile_w * columns, tile_h * rows), "white")
        draw = ImageDraw.Draw(sheet)
        for place, row in enumerate(page.itertuples()):
            with Image.open(DATA_ROOT / row.file_name) as picture:
                picture = ImageOps.exif_transpose(picture).convert("RGB")
                picture.thumbnail((330, 195))
            left = place % columns * tile_w + 5
            top = place // columns * tile_h + 5
            sheet.paste(picture, (left + (330 - picture.width) // 2, top))
            lines = [
                f"#{row.source_index} target={row.target} noisy={row.noisy_label}",
                f"against={row.against}/{row.models} confidence={row.confidence:+.2f}",
                f"teacher={row.teacher} top={row.top} second={row.source_second}",
                row.file_name.split("/")[-1][:24],
            ]
            for line_number, line in enumerate(lines):
                draw.text((left, top + 198 + 16 * line_number), line, fill="black")
        path = OUTPUT.with_name(f"curated_oof_audit_{page_number}.jpg")
        sheet.save(path, quality=94)
        print("saved", path)


def main():
    table = pd.read_csv(MANIFEST).reset_index(drop=True)
    copy_groups = pd.read_csv(COPY_GROUPS).set_index("file_name")
    noisy = pd.read_csv(DATA_ROOT / "manifest.csv").set_index("file_name")["label"]
    all_features = np.load(FEATURES)["raw_features"]
    features = all_features[table["source_index"].to_numpy()]
    targets = table["target"].to_numpy()

    table["copy_group"] = table["file_name"].map(copy_groups["copy_group"])
    table["noisy_label"] = table["file_name"].map(noisy).map(
        {"domestic": 0, "wild": 1}
    )

    predictions = []
    signed_margins = []
    reports = []
    settings = [(0.003, 1.25), (0.01, 1.75), (0.03, 2.5)]
    group_columns = ["copy_group", "source_second"]
    for group_column in group_columns:
        groups = table[group_column].to_numpy()
        for seed in SEEDS:
            for c, wild_weight in settings:
                scores, cutoff, score = get_oof(
                    features, targets, groups, c, wild_weight, seed
                )
                predictions.append(scores > cutoff)
                direction = np.where(targets == 1, 1.0, -1.0)
                scale = np.std(scores - cutoff) or 1.0
                signed_margins.append((scores - cutoff) * direction / scale)
                reports.append(
                    {
                        "groups": group_column,
                        "seed": seed,
                        "c": c,
                        "wild_weight": wild_weight,
                        "f1": score,
                        "cut": cutoff,
                    }
                )

    predictions = np.stack(predictions)
    signed_margins = np.stack(signed_margins)
    table["models"] = len(predictions)
    table["against"] = (predictions != targets[None, :]).sum(axis=0)
    table["confidence"] = -signed_margins.mean(axis=0)
    table["teacher_conflict"] = table["teacher"] != table["target"]
    table["noisy_conflict"] = table["noisy_label"] != table["target"]
    table = table.sort_values(
        ["against", "confidence", "teacher_conflict"], ascending=[False, False, False]
    )
    table.to_csv(OUTPUT, index=False)
    pd.DataFrame(reports).to_csv(
        OUTPUT.with_name("curated_oof_runs.csv"), index=False
    )
    print(pd.DataFrame(reports).groupby("groups")["f1"].describe().to_string())
    print("\nMost suspicious rows")
    print(
        table[
            [
                "source_index",
                "target",
                "against",
                "models",
                "confidence",
                "teacher",
                "top",
                "source_second",
                "file_name",
            ]
        ]
        .head(80)
        .to_string(index=False)
    )
    table.to_csv(OUTPUT, index=False)
    print("saved", OUTPUT)
    draw_pages(table)


if __name__ == "__main__":
    main()
