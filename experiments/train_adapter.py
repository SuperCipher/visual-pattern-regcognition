"""Train a small linear adapter on frozen SigLIP crop embeddings from Pat's labels, and check
whether more labels help (a learning curve).

The adapter is a d x d matrix W, started at the identity (so it starts as today's matcher), applied
to the crop side only: q = normalise(W x). The catalog embeddings stay as they are. Training pulls
each labelled crop toward its picked decor (and "also fine" decors) and away from the rest of the
catalog (InfoNCE over the catalog), with a penalty for moving W away from the identity.

Usage (from the repo root, no models or API calls; seconds on a CPU):
    uv run experiments/train_adapter.py --labels labels.json
    uv run experiments/train_adapter.py --labels labels.json --crops ... --index ... --projects ...

Evaluation:
  learning curve  leave-one-photo-out over the labelled photos: train on n labels from the other
                  photos (several random draws), score the held-out photo's labels by the rank of
                  Pat's pick in today's auto-mode ranking with the adapted embedding
  other projects  train on every label, then the step 2 metrics on the portfolio projects that
                  have no labels (does it generalise, or only learn this one project?)
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

import tune_rank as tr

from matcher.rank import CatalogIndex, rank

TEMP = 0.05
REG = 0.1
STEPS = 50
LR = 0.002


@dataclass(frozen=True)
class Example:
    project: str
    photo: str
    surface: int
    family: str
    x: np.ndarray  # crop embedding
    lab: np.ndarray
    pos: tuple[int, ...]  # catalog row indexes of the pick and "also fine" decors (pick first)


def normalise(v: np.ndarray) -> np.ndarray:
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def fit(
    examples: list[Example], E: np.ndarray, reg: float = REG, steps: int = STEPS, lr: float = LR
) -> np.ndarray:
    """Gradient descent on mean multi-positive InfoNCE + reg * ||W - I||^2 (full batch, Adam)."""
    d = E.shape[1]
    W = np.eye(d)
    if not examples:
        return W
    X = np.stack([e.x for e in examples]).astype(np.float64)  # (n, d)
    P = np.zeros((len(examples), E.shape[0]))
    for i, e in enumerate(examples):
        P[i, list(e.pos)] = 1.0 / len(e.pos)
    m = np.zeros_like(W)
    v = np.zeros_like(W)
    for t in range(1, steps + 1):
        Z = X @ W.T  # (n, d)
        norm = np.linalg.norm(Z, axis=1, keepdims=True)
        Q = Z / norm
        logits = Q @ E.T / TEMP
        logits -= logits.max(axis=1, keepdims=True)
        prob = np.exp(logits)
        prob /= prob.sum(axis=1, keepdims=True)
        dlogits = (prob - P) / len(examples)  # d loss / d logits
        dQ = dlogits @ E / TEMP
        dZ = (dQ - Q * (dQ * Q).sum(axis=1, keepdims=True)) / norm  # through the normalisation
        g = dZ.T @ X + 2 * reg * (W - np.eye(d))
        m = 0.9 * m + 0.1 * g
        v = 0.999 * v + 0.001 * g * g
        W -= lr * (m / (1 - 0.9**t)) / (np.sqrt(v / (1 - 0.999**t)) + 1e-8)
    return W


def pick_rank(index: CatalogIndex, e: Example, W: np.ndarray) -> tuple[int, bool]:
    """1-based rank of the pick among distinct codes (auto mode), and whether any positive is in the top 5."""
    q = normalise(W @ e.x)
    top = [m.code for m in rank(index, q, e.lab, e.family or None, k=len(index.codes), category_mode="auto")]
    pick = index.codes[e.pos[0]]
    r = top.index(pick) + 1 if pick in top else len(top) + 1
    pos_codes = {index.codes[p] for p in e.pos}
    return r, bool(pos_codes & set(top[:5]))


def score(index: CatalogIndex, test: list[Example], W: np.ndarray) -> dict[str, float]:
    rs = [pick_rank(index, e, W) for e in test]
    n = len(rs) or 1
    return {
        "mrr": sum(1 / r for r, _ in rs) / n,
        "top1": sum(r == 1 for r, _ in rs) / n,
        "top5": sum(r <= 5 for r, _ in rs) / n,
        "any5": sum(a for _, a in rs) / n,
        "n": len(rs),
    }


def learning_curve(
    index, examples: list[Example], sizes: list[int | None], draws: int, seed: int = 0, reg: float = REG
):
    """Leave-one-photo-out: for each training size, mean held-out metrics over photos and draws.

    A size of None trains on every label from the other photos.
    """
    rng = np.random.default_rng(seed)
    photos = sorted({(e.project, e.photo) for e in examples})
    rows = []
    for n in sizes:
        acc: dict[str, list[float]] = {"mrr": [], "top1": [], "top5": [], "any5": []}
        weights = []
        for ph in photos:
            test = [e for e in examples if (e.project, e.photo) == ph]
            pool = [e for e in examples if (e.project, e.photo) != ph]
            if n is not None and n > len(pool):
                continue
            for _ in range(draws if n and n < len(pool) else 1):
                train = pool if n is None else [pool[i] for i in rng.choice(len(pool), size=n, replace=False)]
                s = score(index, test, fit(train, index.embeddings, reg=reg))
                for k, vals in acc.items():
                    vals.append(s[k])
                weights.append(len(test))
        if weights:
            w = np.array(weights, dtype=float)
            rows.append(
                {
                    "n": "all other photos" if n is None else n,
                    **{k: float(np.average(v, weights=w)) for k, v in acc.items()},
                }
            )
    return rows


def load_examples(labels: list[dict], crops: list[tr.Crop], strengths, index: CatalogIndex) -> list[Example]:
    by_key = {(str(c.project), c.photo, c.surface): c for c in crops}
    row = {}
    for i, code in enumerate(index.codes):
        row.setdefault(code, i)  # first row per code (the normal sheet, not its Flip)
    s = strengths.index(0.5)
    out = []
    for lab in labels:
        lab = lab.get("data", lab)
        c = by_key.get((str(lab.get("project")), lab.get("photo"), lab.get("surface")))
        if c is None or lab.get("status") != "labelled" or lab.get("pick") not in row:
            continue
        pos = (row[lab["pick"]], *(row[a] for a in lab.get("also", []) if a in row and a != lab["pick"]))
        out.append(Example(str(c.project), c.photo, c.surface, c.family, c.embedding, c.labs[s], pos))
    return out


def render(curve: list[dict], other: list[tuple[str, tr.Metrics]], n_labels: int, n_photos: int) -> str:
    lines = [
        "# Adapter learning curve",
        "",
        (
            f"{n_labels} labelled crops from {n_photos} photos. Held out one photo at a time; "
            "rank of Pat's pick in the auto-mode ranking (284 decors)."
        ),
        "",
        "| Training labels | MRR | Pick is #1 | Pick in top 5 | Pick or also-fine in top 5 |",
        "|---|---|---|---|---|",
        *(
            f"| {r['n']}{' (today, no adapter)' if r['n'] == 0 else ''} | {r['mrr']:.3f} | {r['top1']:.0%} "
            f"| {r['top5']:.0%} | {r['any5']:.0%} |"
            for r in curve
        ),
    ]
    if other:
        lines += [
            "",
            "Unlabelled portfolio projects (step 2 metrics), adapter trained on every label:",
            "",
            "| Settings | MRR | Decor recall@5 | Decor recall@10 | Photo hit@5 |",
            "|---|---|---|---|---|",
            *(f"| {n} | {m.mrr:.3f} | {m.recall5:.0%} | {m.recall10:.0%} | {m.hit5:.0%} |" for n, m in other),
        ]
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--labels", type=Path, required=True, help="labels exported from the labelling page")
    ap.add_argument("--crops", type=Path, help="crop cache (default: match_projects.py's)")
    ap.add_argument("--index", type=Path, help="catalog index .npz")
    ap.add_argument("--projects", type=Path, default=ROOT / "catalog" / "projects.json")
    ap.add_argument("--draws", type=int, default=5)
    ap.add_argument("--reg", type=float, default=REG)
    ap.add_argument("--report", type=Path, default=ROOT / "experiments" / "results_adapter.md")
    ap.add_argument("--save", type=Path, help="write the adapter trained on every label (.npy)")
    args = ap.parse_args()

    import match_projects as mp

    from catalog.build_index import slug

    model = tr.DEFAULT_MODEL
    crops_path = args.crops or mp.prompt_dir(mp.DEFAULT_PROMPT) / f"crops-{slug(model)}.npz"
    index = CatalogIndex.load(args.index or ROOT / "catalog" / "index" / f"{slug(model)}.npz")
    crops, strengths = tr.load_crops(crops_path)
    examples = load_examples(json.loads(args.labels.read_text()), crops, strengths, index)
    photos = {(e.project, e.photo) for e in examples}
    if len(photos) < 2:
        sys.exit("Need labels from at least 2 photos.")
    smallest_pool = len(examples) - max(sum((e.project, e.photo) == p for e in examples) for p in photos)
    sizes = [0, *[n for n in (5, 10, 20, 40, 80, 160) if n <= smallest_pool], None]
    curve = learning_curve(index, examples, sizes, args.draws, reg=args.reg)

    W = fit(examples, index.embeddings, reg=args.reg)
    if args.save:
        np.save(args.save, W.astype(np.float32))
    known = set(index.codes)
    labelled = {e.project for e in examples}
    projects = json.loads(args.projects.read_text())
    expected = {p["id"]: tuple(c for c in p["decor_codes"] if c in known) for p in projects}
    rest = [c for c in crops if str(c.project) not in labelled and expected.get(c.project)]
    other = []
    if rest:
        adapted = [replace(c, embedding=normalise(W @ c.embedding).astype(np.float32)) for c in rest]
        other = [
            (
                "Today (no adapter)",
                tr.metrics(tr.photo_results(rest, index, expected, tr.DEFAULT, strengths)),
            ),
            ("With adapter", tr.metrics(tr.photo_results(adapted, index, expected, tr.DEFAULT, strengths))),
        ]
    report = render(curve, other, len(examples), len(photos))
    args.report.write_text(report)
    print(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
