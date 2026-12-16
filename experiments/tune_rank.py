"""Sweep the ranking settings on cached crops and check whether any beat today's defaults.

Needs the crop cache that match_projects.py writes (no images, models or API calls here):
    uv run --extra ml experiments/match_projects.py --models google/siglip-base-patch16-224
    uv run experiments/tune_rank.py
    uv run experiments/tune_rank.py --ratings /path/to/ratings.json   # also check Pat's review ratings

What it does, all in "auto" category mode:
1. Coordinate search: one setting at a time over a small grid, keeping the best value, two passes.
   Objective: MRR of the named decors, then recall@5, then photo hit@5 (see match_projects.py).
2. Leave-one-project-out: the search runs on 6 projects and is scored on the 7th, for each project.
   This is the honest estimate; the in-sample numbers of step 1 always look better.
3. Adoption rule: the tuned settings are only recommended if the held-out MRR beats the defaults and
   held-out recall@5 and photo hit@5 don't drop, and no surface Pat rated "good" loses its top decor
   from the top 5.

Writes experiments/results_tuning.md and experiments/results_tuning.json (tuned settings).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable, Iterable, Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

import match_projects as mp

from catalog.build_index import slug
from matcher.colour import LIGHTING_STRENGTH
from matcher.rank import DEFAULT_PARAMS, CatalogIndex, RankParams, rank

DEFAULT_MODEL = "google/siglip-base-patch16-224"
K = 5


@dataclass(frozen=True)
class Crop:
    project: int
    photo: str
    surface: int
    family: str
    embedding: np.ndarray
    labs: np.ndarray  # (len(strengths), 3)


@dataclass(frozen=True)
class Config:
    params: RankParams
    strength: float = LIGHTING_STRENGTH


@dataclass(frozen=True)
class Metrics:
    mrr: float
    recall5: float
    recall10: float
    hit5: float

    def key(self) -> tuple[float, float, float]:
        return (round(self.mrr, 6), self.recall5, self.hit5)


DEFAULT = Config(DEFAULT_PARAMS)


# ---------------------------------------------------------------- search space

Setter = Callable[[Config, object], Config]


def _field(name: str) -> Setter:
    return lambda c, v: replace(c, params=replace(c.params, **{name: v}))


def _colour(category: str) -> Setter:
    return lambda c, v: replace(
        c, params=replace(c.params, colour_weight={**c.params.colour_weight, category: v})
    )


GRID: list[tuple[str, Setter, Sequence[object]]] = [
    (
        "default_colour_weight",
        _field("default_colour_weight"),
        (0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5, 0.75, 1.0),
    ),
    ("colour_weight.solid_colour", _colour("solid_colour"), (0.5, 0.75, 1.0, 1.5, 2.0, 3.0)),
    ("colour_weight.metal", _colour("metal"), (0.0, 0.15, 0.3, 0.5, 0.75, 1.0)),
    ("colour_weight.fabric", _colour("fabric"), (0.0, 0.15, 0.3, 0.5, 0.75, 1.0)),
    ("soft_bonus", _field("soft_bonus"), (0.0, 0.05, 0.1, 0.15, 0.2, 0.3)),
    (
        "family_mode",
        _field("family_mode"),
        (
            {"plaster": "soft"},
            {},
            {"plaster": "soft", "paint": "soft"},
            {"plaster": "soft", "stone": "soft"},
            {"plaster": "soft", "paint": "soft", "stone": "soft"},
        ),
    ),
    ("lighting_strength", lambda c, v: replace(c, strength=v), mp.LIGHTING_STRENGTHS),
]


# ---------------------------------------------------------------- pure helpers


def load_crops(path: Path) -> tuple[list[Crop], tuple[float, ...]]:
    d = np.load(path)
    strengths = tuple(float(s) for s in d["strengths"])
    crops = [
        Crop(int(p), str(ph), int(s), str(f), e, lab)
        for p, ph, s, f, e, lab in zip(
            d["project"], d["photo"], d["surface"], d["family"], d["embedding"], d["labs"], strict=True
        )
    ]
    return crops, strengths


def rank_crop(crop: Crop, index: CatalogIndex, cfg: Config, strengths: Sequence[float], k: int):
    lab = crop.labs[strengths.index(cfg.strength)].astype(np.float64)
    return rank(index, crop.embedding, lab, crop.family or None, k=k, category_mode="auto", params=cfg.params)


def photo_results(
    crops: Iterable[Crop], index: CatalogIndex, expected: dict[int, tuple[str, ...]], cfg: Config, strengths
) -> list[mp.PhotoResult]:
    by_photo: dict[tuple[int, str], list[mp.SurfaceMatch]] = {}
    for c in crops:
        top = rank_crop(c, index, cfg, strengths, mp.DEPTH)
        sm = mp.SurfaceMatch(c.family, (0, 0, 0, 0), tuple(m.code for m in top), tuple(m.score for m in top))
        by_photo.setdefault((c.project, c.photo), []).append(sm)
    return [
        mp.PhotoResult(p, ph, index.model, "auto", expected.get(p, ()), tuple(ss))
        for (p, ph), ss in by_photo.items()
        if expected.get(p)
    ]


def metrics(results: list[mp.PhotoResult]) -> Metrics:
    pairs = {(r.project, c) for r in results for c in r.expected}
    n = len(pairs) or 1
    return Metrics(
        mrr=mp.mrr(results),
        recall5=len(mp.found_codes(results, 5)) / n,
        recall10=len(mp.found_codes(results, 10)) / n,
        hit5=sum(mp.hit(r, 5) for r in results) / (len(results) or 1),
    )


def search(evaluate: Callable[[Config], Metrics], start: Config = DEFAULT, passes: int = 2) -> Config:
    """Coordinate search: for each setting keep the grid value with the best metrics key.

    Ties keep the current value, so a setting only moves when it measurably helps.
    """
    best, best_key = start, evaluate(start).key()
    for _ in range(passes):
        changed = False
        for _, setter, values in GRID:
            for v in values:
                cand = setter(best, v)
                k = evaluate(cand).key()
                if k > best_key:
                    best, best_key, changed = cand, k, True
        if not changed:
            break
    return best


def describe(cfg: Config) -> dict:
    d = asdict(cfg.params)
    return {
        **{k: dict(v) if isinstance(v, dict) else v for k, v in d.items()},
        "lighting_strength": cfg.strength,
    }


def diff(cfg: Config) -> list[str]:
    a, b = describe(DEFAULT), describe(cfg)
    return [f"`{k}`: {a[k]} → {b[k]}" for k in a if a[k] != b[k]]


def ratings_check(
    ratings: list[dict], crops: list[Crop], index: CatalogIndex, cfg: Config, strengths
) -> dict[str, tuple[int, int]]:
    """Against Pat's review ratings (one per surface; a soft-mode rating wins over a hard one).

    good kept      'good' surfaces whose rated top decor is still in the new top 5
    wrong changed  'wrong' surfaces whose new top 5 shares at most 2 decors with the rated top 5
    """
    latest: dict[tuple[int, str, int], dict] = {}
    for r in sorted(ratings, key=lambda r: r["mode"] == "soft"):
        latest[(r["project"], r["photo"], r["surface"])] = r
    by_key = {(c.project, c.photo, c.surface): c for c in crops}
    good = [0, 0]
    wrong = [0, 0]
    for key, r in latest.items():
        crop = by_key.get(key)
        if crop is None or not r["top5"]:
            continue
        new = [m.code for m in rank_crop(crop, index, cfg, strengths, K)]
        if r["rating"] == "good":
            good[1] += 1
            good[0] += r["top5"][0] in new
        elif r["rating"] == "wrong":
            wrong[1] += 1
            wrong[0] += len(set(new) & set(r["top5"])) <= 2
    return {"good kept": tuple(good), "wrong changed": tuple(wrong)}


def render(rows: list[tuple[str, Metrics]], changes: list[str], verdict: str, ratings: dict | None) -> str:
    lines = [
        "# Ranking settings sweep (auto mode)",
        "",
        "| Settings | MRR | Decor recall@5 | Decor recall@10 | Photo hit@5 |",
        "|---|---|---|---|---|",
        *(f"| {n} | {m.mrr:.3f} | {m.recall5:.0%} | {m.recall10:.0%} | {m.hit5:.0%} |" for n, m in rows),
        "",
        "Tuned settings (searched on all projects): "
        + ("; ".join(changes) if changes else "same as defaults"),
        "",
    ]
    if ratings:
        lines += [
            "| Pat's ratings | Defaults | Tuned |",
            "|---|---|---|",
            *(f"| {k} | {d[0]}/{d[1]} | {t[0]}/{t[1]} |" for k, (d, t) in ratings.items()),
            "",
        ]
    return "\n".join([*lines, f"**Verdict:** {verdict}", ""])


# ---------------------------------------------------------------- side effects


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--crops", type=Path, help="default: experiments/out/projects/<vlm>/crops-<model>.npz")
    ap.add_argument("--catalog", type=Path, default=mp.CATALOG)
    ap.add_argument("--ratings", type=Path, help="review page ratings JSON (list of rating rows)")
    ap.add_argument("--report", type=Path, default=ROOT / "experiments" / "results_tuning.md")
    args = ap.parse_args()

    crops_path = args.crops or mp.prompt_dir(mp.DEFAULT_PROMPT) / f"crops-{slug(args.model)}.npz"
    crops, strengths = load_crops(crops_path)
    index = CatalogIndex.load(args.catalog / "index" / f"{slug(args.model)}.npz")
    known = set(index.codes)
    projects = json.loads((args.catalog / "projects.json").read_text())
    expected = {p["id"]: tuple(c for c in p["decor_codes"] if c in known) for p in projects}
    project_ids = sorted({c.project for c in crops if expected.get(c.project)})
    print(f"{len(crops)} crops, {len(project_ids)} projects with named decors")

    def evaluator(ids: set[int]) -> Callable[[Config], Metrics]:
        subset = [c for c in crops if c.project in ids]
        return lambda cfg: metrics(photo_results(subset, index, expected, cfg, strengths))

    every = set(project_ids)
    tuned = search(evaluator(every))

    held_tuned: list[mp.PhotoResult] = []
    held_default: list[mp.PhotoResult] = []
    for p in project_ids:
        fold = search(evaluator(every - {p}))
        test = [c for c in crops if c.project == p]
        held_tuned += photo_results(test, index, expected, fold, strengths)
        held_default += photo_results(test, index, expected, DEFAULT, strengths)
        print(f"  fold {p}: {'; '.join(diff(fold)) or 'defaults'}")

    full = evaluator(every)
    rows = [
        ("Defaults (today)", full(DEFAULT)),
        ("Tuned, in-sample (optimistic)", full(tuned)),
        ("Tuned, leave-one-project-out", metrics(held_tuned)),
        ("Defaults, same folds", metrics(held_default)),
    ]
    rating_rows = None
    good_ok = True
    if args.ratings:
        ratings = json.loads(args.ratings.read_text())
        d = ratings_check(ratings, crops, index, DEFAULT, strengths)
        t = ratings_check(ratings, crops, index, tuned, strengths)
        rating_rows = {k: (d[k], t[k]) for k in d}
        good_ok = t["good kept"][0] >= d["good kept"][0]

    lo, base = rows[2][1], rows[3][1]
    adopt = (
        bool(diff(tuned))
        and lo.mrr > base.mrr
        and lo.recall5 >= base.recall5
        and lo.hit5 >= base.hit5
        and good_ok
    )
    verdict = (
        "adopt the tuned settings (held-out MRR up, nothing else down)."
        if adopt
        else "keep today's defaults (the tuned settings don't pass the adoption rule)."
    )
    report = render(rows, diff(tuned), verdict, rating_rows)
    args.report.write_text(report)
    out = args.report.with_suffix(".json")
    out.write_text(
        json.dumps({"adopt": adopt, "tuned": describe(tuned), "default": describe(DEFAULT)}, indent=1)
    )
    print(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
