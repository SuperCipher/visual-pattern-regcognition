"""Offline tests for the labelling export and label pull (toy catalog, no models or photos).

Run from the repo root:  uv run python -m unittest experiments/test_labelling.py
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

import export_labelling as el
import match_projects as mp
import pull_labels as pl
import train_adapter as ta

from catalog.build_index import slug
from matcher.rank import CatalogIndex


def unit(v) -> np.ndarray:
    v = np.asarray(v, dtype=np.float32)
    return v / np.linalg.norm(v)


def toy_index(n: int = 30) -> CatalogIndex:
    rng = np.random.default_rng(1)
    emb = rng.normal(size=(n, 8)).astype(np.float32)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    return CatalogIndex(
        codes=[f"D-{i:02d}" for i in range(n)],
        variants=[""] * n,
        names=[f"Decor {i}" for i in range(n)],
        categories=["wood" if i % 2 else "stone" for i in range(n)],
        embeddings=emb,
        labs=rng.uniform(20, 80, size=(n, 3)).astype(np.float32),
        model="toy",
    )


class HelperTests(unittest.TestCase):
    def test_doc_key_is_one_safe_segment(self) -> None:
        self.assertEqual(el.doc_key("634", "IMG 1/a.jpg", 2), "634__IMG-1-a.jpg__2")

    def test_candidates_mix_auto_and_whole_catalog(self) -> None:
        index = toy_index()
        c = el.LabelCrop("1", "a.jpg", 0, "wood", (0, 0, 1000, 1000), index.embeddings[4], index.labs[4])
        codes = el.candidates(index, c)
        self.assertEqual(len(codes), 20)
        self.assertEqual(len(set(codes)), 20)
        cats = dict(zip(index.codes, index.categories, strict=True))
        self.assertTrue(all(cats[x] == "wood" for x in codes[:15]))  # auto mode: wood is a hard filter
        self.assertIn("stone", {cats[x] for x in codes[15:]})  # then the whole catalog

    def test_to_pairs(self) -> None:
        crops = [{"key": "k1", "project": "1", "photo": "a.jpg", "surface": 0},
                 {"key": "k2", "project": "1", "photo": "a.jpg", "surface": 1}]  # fmt: skip
        docs = [
            {
                "id": "k1",
                "data": {"key": "k1", "status": "labelled", "pick": "D-01", "also": ["D-02", "D-01", "ZZ"]},
            },
            {"key": "k2", "status": "bad", "pick": None, "also": []},
            {"key": "gone", "status": "labelled", "pick": "D-01", "also": []},
        ]
        pairs, counts = pl.to_pairs(docs, crops, {"D-01", "D-02"})
        self.assertEqual(
            pairs, [{"project": "1", "photo": "a.jpg", "surface": 0, "pick": "D-01", "also": ["D-02"]}]
        )
        self.assertEqual(dict(counts), {"labelled": 1, "bad": 1, "unknown": 1})


class ExportTests(unittest.TestCase):
    def test_export_end_to_end(self) -> None:
        index = toy_index()
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            cat = tmp / "catalog"
            (cat / "index").mkdir(parents=True)
            (cat / "images").mkdir()
            (cat / "projects" / "7").mkdir(parents=True)
            index.save(cat / "index" / f"{slug('toy')}.npz")
            products = []
            for i, code in enumerate(index.codes):
                Image.new("RGB", (200, 200), (i * 8, 100, 50)).save(cat / "images" / f"{code}.jpg")
                products.append({"code": code, "name": f"Decor {i}", "decor_category": index.categories[i],
                                 "url": "https://example.com", "image_file": f"images/{code}.jpg"})  # fmt: skip
            (cat / "products.json").write_text(json.dumps(products))
            (cat / "projects.json").write_text(
                json.dumps([{"id": 7, "title": "Villa", "decor_codes": ["D-03", "X"]}])
            )
            Image.new("RGB", (1200, 800), (120, 90, 60)).save(cat / "projects" / "7" / "p.jpg")
            labs = np.repeat(index.labs[3][None].astype(np.float64), 5, axis=0)
            rows = [
                (7, "p.jpg", 0, ("wood", (0, 0, 500, 1000), index.embeddings[3], labs[2]), labs),
                (7, "p.jpg", 1, ("stone", (500, 0, 1000, 500), index.embeddings[6], labs[2]), labs),
            ]
            crops = tmp / "crops.npz"
            mp.save_crop_cache(crops, rows)
            out = tmp / "out"
            argv = ["x", "--model", "toy", "--catalog", str(cat), "--crops", str(crops), "--out", str(out)]
            with mock.patch.object(sys, "argv", argv):
                self.assertEqual(el.main(), 0)
            data = json.loads((out / "data.json").read_text())
            catalog = json.loads((out / "catalog.json").read_text())
        self.assertEqual([c["key"] for c in data["crops"]], ["7__p.jpg__0", "7__p.jpg__1"])
        first = data["crops"][0]
        self.assertEqual((first["title"], first["named"], first["photoKey"]), ("Villa", ["D-03"], "7/p.jpg"))
        self.assertEqual(first["candidates"][0], "D-03")
        self.assertTrue(first["img"].startswith("data:image/jpeg;base64,"))
        self.assertIn("7/p.jpg", data["photos"])
        self.assertEqual(len(catalog), 30)


class AdapterTests(unittest.TestCase):
    def test_fit_starts_at_identity_and_learns_a_pair(self) -> None:
        index = toy_index()
        self.assertTrue(np.allclose(ta.fit([], index.embeddings), np.eye(8)))
        # a crop that looks like decor 3 but was labelled decor 5: the adapter should move it toward 5
        x = index.embeddings[3]
        ex = ta.Example("1", "a.jpg", 0, "", x, index.labs[5].astype(np.float64), (5,))
        before = ta.score(index, [ex], np.eye(8))["mrr"]
        W = ta.fit([ex], index.embeddings, reg=0.01, steps=200, lr=0.01)
        self.assertGreater(ta.score(index, [ex], W)["mrr"], before)


if __name__ == "__main__":
    unittest.main()
