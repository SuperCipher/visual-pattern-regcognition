"""Step 2 check: do Pat's real portfolio photos match the decors each project says it used?

For every photo in catalog/projects/<id>/:
  1. list surfaces with the vision model (cached in experiments/out/projects/, so re-runs are free)
  2. crop each surface, embed it, rank catalog decors (matcher/rank.py)
  3. compare the top-k decor codes with the codes named on the project page

Usage (from the repo root, after catalog/scrape_site.py and catalog/build_index.py):
    export OPENROUTER_API_KEY=...
    uv run --extra ml experiments/match_projects.py
    uv run --extra ml experiments/match_projects.py --models colorhist   # fast, no model download

    uv run --extra ml experiments/match_projects.py --prompt experiments/prompts/surface_list_v2-small.md

Writes experiments/results_step2.md, experiments/out/projects/matches.json and a crop cache
(experiments/out/projects/<prompt>/crops-<model>.npz) that experiments/tune_rank.py sweeps in seconds.
Surfaces for a non-default prompt are cached in their own folder, so variants never mix.

Metrics, per embedding model and mode:
  decor recall@k  share of (project, named decor) pairs found in the top-k of any surface in any
                  photo of that project
  MRR             mean over those pairs of 1 / (best rank of the decor, up to DEPTH; else 0). Moves when
                  a decor climbs from rank 9 to 3, which recall@5 can't see on only 8 pairs
  photo hit@k     share of photos where some named decor is in the top-k of some surface
  chance          photo hit@k a random ranking would get with the same number of surfaces
Named decors that are not in the scraped catalog can never match, so they are left out of
decor recall and listed under the table.
Modes:
  hard            VLM boxes, only decors in the category mapped from the material family
  soft            VLM boxes, all decors, with a bonus for that category
  auto            hard for families the vision model labels reliably, soft for plaster
  auto-hub        auto, minus a share of each decor's hub score (decors that match every crop).
                  Hub scores come from all VLM crops in this run; they use no labels.
  no-category     VLM boxes, ranking over the whole catalog
  whole-photo     no VLM, the full photo as one surface (baseline)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

import run_vlm

from catalog.build_index import slug
from matcher.colour import main_lab
from matcher.embed import load_embedder
from matcher.rank import DEFAULT_PARAMS, HUB_WEIGHT, CatalogIndex, RankParams, hub_scores, rank
from matcher.service import crop

CATALOG = ROOT / "catalog"
OUT = ROOT / "experiments" / "out" / "projects"
VLM = "qwen/qwen3-vl-235b-a22b-instruct"
DEFAULT_PROMPT = ROOT / "experiments" / "prompts" / "surface_list.md"
DEPTH = 20  # ranks kept per surface for MRR and recall@10 (matches.json keeps only --k)
LIGHTING_STRENGTHS = (0.0, 0.25, 0.5, 0.75, 1.0)  # gray-world strengths saved in the crop cache
MODES = ("hard", "soft", "auto", "auto-hub", "no-category", "whole-photo")
CATEGORY_MODE = {
    "hard": "hard",
    "soft": "soft",
    "auto": "auto",
    "auto-hub": "auto",
    "no-category": "off",
    "whole-photo": "off",
}
HUB_MODES = {"auto-hub"}
WHOLE = (0.0, 0.0, 1000.0, 1000.0)


@dataclass(frozen=True)
class SurfaceMatch:
    family: str
    box: tuple[float, float, float, float]  # 0-1000 normalised
    codes: tuple[str, ...]  # top-k decor codes, best first
    scores: tuple[float, ...]


@dataclass(frozen=True)
class PhotoResult:
    project: int
    photo: str
    model: str
    mode: str
    expected: tuple[str, ...]  # named on the project page and present in the catalog
    surfaces: tuple[SurfaceMatch, ...]


# ---------------------------------------------------------------- pure helpers


def trim(s: SurfaceMatch, k: int) -> SurfaceMatch:
    return replace(s, codes=s.codes[:k], scores=s.scores[:k])


def hit(result: PhotoResult, k: int) -> bool:
    return any(code in result.expected for s in result.surfaces for code in s.codes[:k])


def found_codes(results: list[PhotoResult], k: int) -> set[tuple[int, str]]:
    return {(r.project, c) for r in results for s in r.surfaces for c in s.codes[:k] if c in r.expected}


def best_ranks(results: list[PhotoResult]) -> dict[tuple[int, str], int]:
    """(project, named decor) -> best 1-based rank over all its photos' surfaces (absent = not in DEPTH)."""
    best: dict[tuple[int, str], int] = {}
    for r in results:
        for s in r.surfaces:
            for i, code in enumerate(s.codes, 1):
                key = (r.project, code)
                if code in r.expected and i < best.get(key, DEPTH + 1):
                    best[key] = i
    return best


def mrr(results: list[PhotoResult]) -> float:
    pairs = {(r.project, c) for r in results for c in r.expected}
    best = best_ranks(results)
    return sum(1 / best[p] for p in pairs if p in best) / len(pairs) if pairs else 0.0


def chance_hit(n_surfaces: int, n_expected: int, n_codes: int, k: int) -> float:
    """P(some expected code appears) if each surface showed k random distinct codes."""
    miss_one = 1.0
    for i in range(k):
        miss_one *= max(n_codes - n_expected - i, 0) / max(n_codes - i, 1)
    return 1 - miss_one**n_surfaces


def summarise(results: list[PhotoResult], n_codes: int) -> list[dict]:
    rows = []
    for model in sorted({r.model for r in results}):
        for mode in MODES:
            rs = [r for r in results if r.model == model and r.mode == mode and r.expected]
            if not rs:
                continue
            pairs = {(r.project, c) for r in rs for c in r.expected}
            rows.append(
                {
                    "model": model,
                    "mode": mode,
                    "photos": len(rs),
                    "recall@1": len(found_codes(rs, 1)) / len(pairs),
                    "recall@5": len(found_codes(rs, 5)) / len(pairs),
                    "recall@10": len(found_codes(rs, 10)) / len(pairs),
                    "mrr": mrr(rs),
                    "hit@1": sum(hit(r, 1) for r in rs) / len(rs),
                    "hit@5": sum(hit(r, 5) for r in rs) / len(rs),
                    "chance@5": sum(chance_hit(len(r.surfaces), len(r.expected), n_codes, 5) for r in rs)
                    / len(rs),
                }
            )
    return rows


def render(rows: list[dict], n_projects: int, n_codes: int, not_in_catalog: list[str] = ()) -> str:
    lines = [
        "# Step 2 results: portfolio photos vs the decors each project names",
        "",
        (
            f"{n_projects} projects with named decors, {rows[0]['photos'] if rows else 0} photos, "
            f"{n_codes} decor codes in the catalog."
        ),
        "",
        (
            "| Embedding | Mode | Decor recall@1 | Decor recall@5 | Decor recall@10 | MRR | Photo hit@1 "
            "| Photo hit@5 | Chance hit@5 |"
        ),
        "|---|---|---|---|---|---|---|---|---|",
    ]
    lines += [
        f"| `{r['model']}` | {r['mode']} | {r['recall@1']:.0%} | {r['recall@5']:.0%} | {r['recall@10']:.0%} "
        f"| {r['mrr']:.3f} | {r['hit@1']:.0%} | {r['hit@5']:.0%} | {r['chance@5']:.0%} |"
        for r in rows
    ]
    if not_in_catalog:
        lines += [
            "",
            f"Named on project pages but not in the catalog (excluded): {', '.join(not_in_catalog)}",
        ]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- side effects


def prompt_dir(prompt_path: Path, vlm: str = VLM) -> Path:
    """Cache folder for a prompt and vision model: the original layout for the default prompt,
    a subfolder otherwise. Each vision model has its own folder."""
    base = OUT / run_vlm.slug(vlm)
    return base if prompt_path.resolve() == DEFAULT_PROMPT.resolve() else base / f"prompt-{prompt_path.stem}"


def surfaces_for(
    photo: Path, project: int, prompt: str, key: str | None, cache_dir: Path | None = None, vlm: str = VLM
) -> list[run_vlm.Surface]:
    """Vision-model surfaces for a photo, from cache when possible."""
    cache = (cache_dir or OUT / run_vlm.slug(vlm)) / str(project) / f"{photo.stem}.json"
    if cache.exists():
        return run_vlm.parse_surfaces(json.loads(cache.read_text()))
    if not key:
        sys.exit(f"No cached surfaces for {photo} and OPENROUTER_API_KEY is not set.")
    res = run_vlm.call_model(vlm, photo, prompt, key, max_side=1280)
    if not res.ok:
        print(f"  ! {photo.name}: {res.error}", file=sys.stderr)
        return []
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(
        json.dumps(
            {
                "surfaces": [asdict(s) for s in res.surfaces],
                "cost_usd": res.cost_usd,
                "latency_s": res.latency_s,
            }
        )
    )
    return res.surfaces


Region = tuple[str, tuple[float, ...], np.ndarray, np.ndarray]  # family, box, embedding, Lab colour


def embed_regions(img: Image.Image, surfaces: list[run_vlm.Surface], embedder, whole: bool) -> list[Region]:
    """Embed each usable surface crop (or the whole photo) once, for every mode to reuse."""
    if whole:
        crops = [("", WHOLE, img)]
    else:
        crops = [(s.family or "", tuple(s.box), c) for s in surfaces if (c := crop(img, s.box)) is not None]
    if not crops:
        return []
    embs = embedder.embed([c for _, _, c in crops])
    return [(f, b, e, main_lab(c, correct_lighting=True)) for (f, b, c), e in zip(crops, embs, strict=True)]


def lab_sweep(img: Image.Image, surfaces: list[run_vlm.Surface]) -> np.ndarray:
    """(n_usable_crops, len(LIGHTING_STRENGTHS), 3) Lab colours, same crop order as embed_regions."""
    crops = [c for s in surfaces if (c := crop(img, s.box)) is not None]
    sweep = [[main_lab(c, True, st) for st in LIGHTING_STRENGTHS] for c in crops]
    return np.array(sweep).reshape(-1, len(LIGHTING_STRENGTHS), 3)


CropRow = tuple[int, str, int, Region, np.ndarray]  # project, photo, surface index, region, lab sweep


def save_crop_cache(path: Path, rows: list[CropRow]) -> None:
    """Everything tune_rank.py needs to re-rank without images or models: one row per VLM crop.

    The surface index is the crop's position among the photo's usable crops, the same index
    matches.json and the review page ratings use.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        project=np.array([r[0] for r in rows], dtype=np.int64),
        photo=np.array([r[1] for r in rows]),
        surface=np.array([r[2] for r in rows], dtype=np.int64),
        family=np.array([r[3][0] for r in rows]),
        box=np.array([r[3][1] for r in rows], dtype=np.float32).reshape(-1, 4),
        embedding=np.stack([r[3][2] for r in rows]).astype(np.float32),
        labs=np.stack([r[4] for r in rows]).astype(np.float32),
        strengths=np.array(LIGHTING_STRENGTHS),
    )


def rank_regions(
    regions: list[Region], index: CatalogIndex, mode: str, k: int, params: RankParams = DEFAULT_PARAMS
) -> tuple[SurfaceMatch, ...]:
    hub_weight = HUB_WEIGHT if mode in HUB_MODES else 0.0
    out = []
    for family, box, emb, lab in regions:
        top = rank(
            index,
            emb,
            lab,
            family or None,
            k=k,
            category_mode=CATEGORY_MODE[mode],
            hub_weight=hub_weight,
            params=params,
        )
        out.append(
            SurfaceMatch(
                family, tuple(box), tuple(m.code for m in top), tuple(round(m.score, 4) for m in top)
            )
        )
    return tuple(out)


def match_photo(
    img: Image.Image, surfaces: list[run_vlm.Surface], embedder, index: CatalogIndex, mode: str, k: int
) -> tuple[SurfaceMatch, ...]:
    return rank_regions(embed_regions(img, surfaces, embedder, mode == "whole-photo"), index, mode, k)


def vlm_usage(cache_dir: Path, photos: list) -> str:
    """Cost and latency per photo from the surface cache (only calls made since both were saved)."""
    costs, lats = [], []
    for pr, ph in photos:
        f = cache_dir / str(pr["id"]) / f"{ph.stem}.json"
        if f.exists():
            d = json.loads(f.read_text())
            if d.get("cost_usd") is not None:
                costs.append(float(d["cost_usd"]))
            if d.get("latency_s") is not None:
                lats.append(float(d["latency_s"]))
    cost = f"${sum(costs) / len(costs):.4f}/photo over {len(costs)}" if costs else "cost unknown"
    lat = f"{sum(lats) / len(lats):.1f}s mean, {max(lats):.1f}s max" if lats else "latency unknown"
    return f"vision model: {cost}; {lat}"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", help="comma-separated; default: every index in catalog/index/")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--report", type=Path, default=ROOT / "experiments" / "results_step2.md")
    ap.add_argument(
        "--prompt", type=Path, default=DEFAULT_PROMPT, help="surface prompt (variants cache apart)"
    )
    ap.add_argument("--vlm", default=VLM, help="OpenRouter vision model that lists surfaces (caches apart)")
    args = ap.parse_args()

    projects = [p for p in json.loads((CATALOG / "projects.json").read_text()) if p["decor_codes"]]
    prompt = args.prompt.read_text()
    cache_dir = prompt_dir(args.prompt, args.vlm)
    key = os.environ.get("OPENROUTER_API_KEY")
    index_files = (
        [CATALOG / "index" / f"{slug(m)}.npz" for m in args.models.split(",")]
        if args.models
        else sorted((CATALOG / "index").glob("*.npz"))
    )

    photos = [
        (pr, ph)
        for pr in projects
        for ph in sorted((CATALOG / "projects" / str(pr["id"])).glob("*"))
        if ph.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
    ]
    surfaces = {ph: surfaces_for(ph, pr["id"], prompt, key, cache_dir, args.vlm) for pr, ph in photos}
    print(f"{len(photos)} photos, {sum(map(len, surfaces.values()))} surfaces ({args.vlm})")
    print(vlm_usage(cache_dir, photos))

    results: list[PhotoResult] = []
    n_codes = 0
    not_in_catalog: set[str] = set()
    for f in index_files:
        index = CatalogIndex.load(f)
        n_codes = len(set(index.codes))
        known = set(index.codes)
        embedder = load_embedder(index.model)
        regions = {}
        cache_rows: list[CropRow] = []
        for pr, ph in photos:
            img = Image.open(ph).convert("RGB")
            regions[ph] = {w: embed_regions(img, surfaces[ph], embedder, w) for w in (False, True)}
            sweep = lab_sweep(img, surfaces[ph])
            cache_rows += [(pr["id"], ph.name, i, r, sweep[i]) for i, r in enumerate(regions[ph][False])]
        if cache_rows:
            save_crop_cache(cache_dir / f"crops-{slug(index.model)}.npz", cache_rows)
        crops = [e for r in regions.values() for _, _, e, _ in r[False]]
        if crops:
            index = replace(index, hub=hub_scores(index.embeddings, np.stack(crops)))
        for pr, ph in photos:
            expected = tuple(c for c in pr["decor_codes"] if c in known)
            not_in_catalog |= set(pr["decor_codes"]) - known
            for mode in MODES:
                tops = rank_regions(regions[ph][mode == "whole-photo"], index, mode, max(args.k, DEPTH))
                results.append(PhotoResult(pr["id"], ph.name, index.model, mode, expected, tops))
        print(f"matched with {index.model}")

    # The review page reads OUT/matches.json: only today's vision model writes there.
    out_dir = OUT if args.vlm == VLM else cache_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    # The review page shows every stored code, so matches.json keeps only the top --k.
    shown = [replace(r, surfaces=tuple(trim(s, args.k) for s in r.surfaces)) for r in results]
    (out_dir / "matches.json").write_text(json.dumps([asdict(r) for r in shown], indent=1))
    report = render(summarise(results, n_codes), len(projects), n_codes, sorted(not_in_catalog))
    args.report.write_text(report)
    print(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
