"""Turn the labelling page's saved labels into training pairs for the adapter.

Input: the page's `labels` collection as JSON (Claude exports it from the artifact database; a list
of documents, each either the label itself or {"id": ..., "data": {...}}). Each label is checked
against the export (data.json) so every pair points at a real crop.

Usage (from the repo root):
    uv run experiments/pull_labels.py path/to/labels-export.json

Writes experiments/out/labels.json:
    {"pairs": [{"project", "photo", "surface", "pick", "also"}], "counts": {status: n}}
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
STATUSES = {"labelled", "skipped", "none", "bad"}


def unwrap(doc: dict) -> dict:
    return doc["data"] if isinstance(doc.get("data"), dict) else doc


def to_pairs(docs: list[dict], crops: list[dict], known_codes: set[str]) -> tuple[list[dict], Counter]:
    """Labelled crops as (crop, pick, also-fine) pairs; counts per status plus 'unknown'."""
    by_key = {c["key"]: c for c in crops}
    counts: Counter = Counter()
    pairs = []
    for doc in map(unwrap, docs):
        crop = by_key.get(doc.get("key", ""))
        status = doc.get("status")
        if crop is None or status not in STATUSES:
            counts["unknown"] += 1
            continue
        counts[status] += 1
        if status != "labelled" or doc.get("pick") not in known_codes:
            continue
        also = [c for c in doc.get("also", []) if c in known_codes and c != doc["pick"]]
        pairs.append({
            "project": crop["project"], "photo": crop["photo"], "surface": crop["surface"],
            "pick": doc["pick"], "also": also,
        })  # fmt: skip
    return sorted(pairs, key=lambda p: (p["project"], p["photo"], p["surface"])), counts


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("export", type=Path, help="labels collection exported from the page's database")
    ap.add_argument("--data", type=Path, default=HERE / "out" / "labelling" / "data.json")
    ap.add_argument("--catalog", type=Path, default=HERE / "out" / "labelling" / "catalog.json")
    ap.add_argument("--out", type=Path, default=HERE / "out" / "labels.json")
    args = ap.parse_args()

    crops = json.loads(args.data.read_text())["crops"]
    codes = {d["code"] for d in json.loads(args.catalog.read_text())}
    pairs, counts = to_pairs(json.loads(args.export.read_text()), crops, codes)
    args.out.write_text(json.dumps({"pairs": pairs, "counts": dict(counts)}, indent=1))
    print(f"{len(pairs)} training pairs; {dict(counts)} -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
