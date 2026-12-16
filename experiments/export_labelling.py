"""Bundle wall crops and the catalog for the decor labelling page (option 3: adapter training data).

Reads the crop cache from match_projects.py (portfolio photos: embedding, colour and box per Qwen
surface), the scraped catalog, and optionally the 11 labelled sample photos. Writes two files that
the labelling page fetches:

    experiments/out/labelling/data.json     crops: JPEG, photo thumbnail, box, 20 candidate decors
    experiments/out/labelling/catalog.json  every decor: code, name, category, swatch (for search)

Usage (from the repo root, after match_projects.py has written the crop cache):
    uv run experiments/export_labelling.py
    uv run --extra ml experiments/export_labelling.py --samples   # also the 11 sample photos

Photos stay out of git (experiments/out/ is ignored); the page is a private artifact.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

import match_projects as mp
import run_vlm
import tune_rank as tr

from catalog.build_index import slug
from matcher.colour import main_lab
from matcher.rank import CatalogIndex, rank
from matcher.service import crop as crop_box

OUT = ROOT / "experiments" / "out" / "labelling"
N_CANDIDATES = 20
N_AUTO = 15  # the rest come from the whole catalog, so a wrong family label can still be fixed
CROP_SIDE, PHOTO_SIDE, SWATCH_SIDE = 480, 640, 160
MAX_FILE_MB = 15.0


@dataclass(frozen=True)
class LabelCrop:
    project: str  # portfolio project id, or "sample"
    photo: str
    surface: int  # index among the photo's usable crops (same as the crop cache and ratings)
    family: str
    box: tuple[float, float, float, float]  # 0-1000
    embedding: np.ndarray
    lab: np.ndarray


# ---------------------------------------------------------------- pure helpers


def doc_key(project: str, photo: str, surface: int) -> str:
    """Database document id for a crop: one path segment of the allowed characters."""
    return re.sub(r"[^A-Za-z0-9_.~:@+-]", "-", f"{project}__{photo}__{surface}")[:200]


def candidates(index: CatalogIndex, c: LabelCrop, n: int = N_CANDIDATES, n_auto: int = N_AUTO) -> list[str]:
    """Today's auto-mode ranking first, then the best of the whole catalog, distinct codes."""
    auto = [m.code for m in rank(index, c.embedding, c.lab, c.family or None, k=n_auto, category_mode="auto")]
    whole = [m.code for m in rank(index, c.embedding, c.lab, None, k=n, category_mode="off")]
    out = list(dict.fromkeys(auto + whole))
    return out[:n]


def jpeg_uri(img: Image.Image, side: int, quality: int = 78) -> str:
    img = img.convert("RGB")
    img.thumbnail((side, side))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def from_cache(crops: list[tr.Crop], strengths: tuple[float, ...], boxes: list[tuple]) -> list[LabelCrop]:
    """Portfolio crops from the crop cache, with the colour the app uses (gray-world 0.5)."""
    s = strengths.index(0.5)
    return [
        LabelCrop(str(c.project), c.photo, c.surface, c.family, tuple(b), c.embedding, c.labs[s])
        for c, b in zip(crops, boxes, strict=True)
    ]


# ---------------------------------------------------------------- side effects


def boxes_from_cache(path: Path) -> list[tuple[float, ...]]:
    return [tuple(float(v) for v in b) for b in np.load(path)["box"]]


def sample_crops(index: CatalogIndex, run_dir: Path, images: Path) -> tuple[list[LabelCrop], dict[str, Path]]:
    """The 11 sample photos: Qwen boxes from the step 1 run, embedded with the index's model."""
    from matcher.embed import load_embedder

    embedder = load_embedder(index.model)
    out: list[LabelCrop] = []
    paths: dict[str, Path] = {}
    for run in sorted(run_dir.glob("*.json")):
        image = images / f"{run.stem}.png"
        if not image.exists():
            continue
        img = Image.open(image).convert("RGB")
        surfaces = run_vlm.parse_surfaces(json.loads(run.read_text()))
        usable = [(s, c) for s in surfaces if (c := crop_box(img, s.box)) is not None]
        if not usable:
            continue
        embs = embedder.embed([c for _, c in usable])
        paths[image.name] = image
        out += [
            LabelCrop("sample", image.name, i, s.family, tuple(s.box), e, main_lab(c, correct_lighting=True))
            for i, ((s, c), e) in enumerate(zip(usable, embs, strict=True))
        ]
    return out, paths


def write_json(path: Path, obj) -> float:
    path.write_text(json.dumps(obj, separators=(",", ":"), ensure_ascii=False))
    mb = path.stat().st_size / 1e6
    if mb > MAX_FILE_MB:
        print(f"  ! {path.name} is {mb:.1f} MB, over the {MAX_FILE_MB} MB budget: lower the JPEG sides")
    return mb


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=tr.DEFAULT_MODEL)
    ap.add_argument("--catalog", type=Path, default=mp.CATALOG)
    ap.add_argument("--crops", type=Path, help="default: the default prompt's crop cache")
    ap.add_argument("--samples", action="store_true", help="also the 11 sample photos (needs --extra ml)")
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()

    cat_dir: Path = args.catalog
    index = CatalogIndex.load(cat_dir / "index" / f"{slug(args.model)}.npz")
    products = json.loads((cat_dir / "products.json").read_text())
    projects = {str(p["id"]): p for p in json.loads((cat_dir / "projects.json").read_text())}

    crops_path = args.crops or mp.prompt_dir(mp.DEFAULT_PROMPT) / f"crops-{slug(args.model)}.npz"
    cached, strengths = tr.load_crops(crops_path)
    crops = from_cache(cached, strengths, boxes_from_cache(crops_path))
    photo_paths = {(c.project, c.photo): cat_dir / "projects" / c.project / c.photo for c in crops}
    if args.samples:
        run_dir = ROOT / "experiments" / "out" / run_vlm.slug(mp.VLM)
        extra, paths = sample_crops(index, run_dir, ROOT / "experiments" / "samples")
        crops += extra
        photo_paths |= {("sample", name): p for name, p in paths.items()}

    known = set(index.codes)
    photos: dict[str, str] = {}
    records = []
    for (project, photo), path in photo_paths.items():
        img = Image.open(path).convert("RGB")
        photo_key = f"{project}/{photo}"
        photos[photo_key] = jpeg_uri(img, PHOTO_SIDE, 72)
        pr = projects.get(project, {})
        for c in (c for c in crops if (c.project, c.photo) == (project, photo)):
            piece = crop_box(img, c.box)
            if piece is None:
                continue
            records.append({
                "key": doc_key(c.project, c.photo, c.surface), "project": c.project, "photo": c.photo,
                "surface": c.surface, "photoKey": photo_key, "title": pr.get("title") or "Sample photo",
                "family": c.family, "box": [round(v, 1) for v in c.box],
                "named": [x for x in pr.get("decor_codes", []) if x in known],
                "candidates": candidates(index, c), "img": jpeg_uri(piece, CROP_SIDE),
            })  # fmt: skip

    decors, seen = [], set()
    for p in products:  # first entry per code wins, so the normal sheet beats its Flip
        img_path = cat_dir / p["image_file"]
        if p["code"] in seen or p["code"] not in known or not img_path.exists():
            continue
        seen.add(p["code"])
        decors.append({
            "code": p["code"], "name": p["name"], "category": p["decor_category"], "url": p.get("url", ""),
            "img": jpeg_uri(Image.open(img_path), SWATCH_SIDE, 75),
        })  # fmt: skip

    args.out.mkdir(parents=True, exist_ok=True)
    mb_data = write_json(args.out / "data.json", {"crops": records, "photos": photos})
    mb_cat = write_json(args.out / "catalog.json", decors)
    print(
        f"{len(records)} crops from {len(photos)} photos ({mb_data:.1f} MB), {len(decors)} decors ({mb_cat:.1f} MB)"
    )
    print(f"-> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
