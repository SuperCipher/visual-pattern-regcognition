"""Pick the group-merge threshold (MERGE_COSINE) on the 11 hand-labelled sample photos.

The web app first trusts Qwen's material groups, then merges groups whose mean embeddings are
nearly identical (matcher/group.py, web/src/match/group.ts). Too low a threshold merges different
materials into one card; too high leaves one material split over two cards. This scores each
threshold with step 1's "same-material agreement" (evaluate.py): over pairs of labelled surfaces,
the share where "same material?" agrees with the hand labels.

Needs the step 1 Qwen outputs and the sample photos (both gitignored):
    uv run --extra ml experiments/tune_merge.py
    uv run --extra ml experiments/tune_merge.py --run-dir experiments/out/prompt-v2-both/qwen...

Boxes too small to crop are left out, as in the app.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

import evaluate
import run_vlm

from matcher.embed import load_embedder
from matcher.group import MERGE_COSINE, GroupInput, group_labels
from matcher.service import crop

HERE = Path(__file__).resolve().parent
VLM = "qwen/qwen3-vl-235b-a22b-instruct"
THRESHOLDS = (*(round(t, 2) for t in np.arange(0.80, 0.99, 0.01)), 1.01)  # 1.01 = never merge

Photo = tuple[list[evaluate.Label], list[evaluate.Pred], np.ndarray]  # labels, usable preds, embeddings


def agreement(photos: list[Photo], threshold: float) -> tuple[int, int]:
    """(pairs that agree, pairs) over all photos after grouping at this threshold."""
    ok = total = 0
    for labels, preds, embs in photos:
        inputs = [GroupInput(p.family, p.group, e) for p, e in zip(preds, embs, strict=True)]
        groups = group_labels(inputs, threshold) if inputs else []
        regrouped = [evaluate.Pred(p.box, p.family, g) for p, g in zip(preds, groups, strict=True)]
        score = evaluate.score_photo(labels, regrouped)
        ok += score["pairs_ok"]
        total += score["pairs"]
    return ok, total


def best_threshold(scores: dict[float, tuple[int, int]], current: float = MERGE_COSINE) -> float:
    """Most agreeing threshold; ties go to the one nearest the current value (no change wins)."""
    return max(scores, key=lambda t: (scores[t][0], -abs(t - current)))


def render(scores: dict[float, tuple[int, int]], best: float) -> str:
    lines = [
        "# Group-merge threshold (same-material agreement on the labelled sample photos)",
        "",
        "| Threshold | Agreeing pairs | Agreement |",
        "|---|---|---|",
    ]
    for t, (ok, n) in scores.items():
        name = "never merge" if t > 1 else f"{t:.2f}"
        mark = " (current)" if t == MERGE_COSINE else ""
        mark += " **best**" if t == best else ""
        lines.append(f"| {name}{mark} | {ok}/{n} | {ok / n if n else 0:.0%} |")
    return "\n".join([*lines, "", f"Best: {best} (current {MERGE_COSINE})", ""])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="google/siglip-base-patch16-224")
    ap.add_argument("--run-dir", type=Path, default=HERE / "out" / run_vlm.slug(VLM))
    ap.add_argument("--images", type=Path, default=HERE / "samples")
    ap.add_argument("--labels", type=Path, default=HERE / "labels.json")
    ap.add_argument("--report", type=Path, default=HERE / "results_merge.md")
    args = ap.parse_args()

    labels = evaluate.load_labels(args.labels)
    embedder = load_embedder(args.model)
    photos: list[Photo] = []
    for run in sorted(args.run_dir.glob("*.json")):
        image = args.images / f"{run.stem}.png"
        if not image.exists():
            continue
        img = Image.open(image).convert("RGB")
        _, preds = evaluate.load_run(run)
        usable = [(p, c) for p in preds if (c := crop(img, p.box)) is not None]
        embs = embedder.embed([c for _, c in usable]) if usable else np.zeros((0, 1))
        photos.append((labels.get(image.name, []), [p for p, _ in usable], embs))
    if not photos:
        sys.exit(f"No Qwen outputs with matching photos in {args.run_dir} and {args.images}.")

    scores = {t: agreement(photos, t) for t in THRESHOLDS}
    report = render(scores, best_threshold(scores))
    args.report.write_text(report)
    print(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
