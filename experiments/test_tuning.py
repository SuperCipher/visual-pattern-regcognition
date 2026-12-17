"""Offline tests for the tuning tools (no models, images or API calls).

Run from the repo root:  uv run python -m unittest experiments/test_tuning.py
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

import evaluate
import match_projects as mp
import tune_merge
import tune_rank as tr

from matcher.group import GroupInput, group_labels, group_surfaces
from matcher.rank import DEFAULT_PARAMS, CatalogIndex, RankParams, rank


def unit(v) -> np.ndarray:
    v = np.asarray(v, dtype=np.float32)
    return v / np.linalg.norm(v)


def toy_index() -> CatalogIndex:
    """Four decors in 3-d embedding space: two woods, one solid colour, one stone."""
    return CatalogIndex(
        codes=["W-1", "W-2", "S-1", "M-1"],
        variants=["", "", "", ""],
        names=["W-1", "W-2", "S-1", "M-1"],
        categories=["wood", "wood", "solid_colour", "stone"],
        embeddings=np.stack([unit([1, 0, 0]), unit([1, 0.4, 0]), unit([0, 1, 0]), unit([0.2, 1, 0])]),
        labs=np.array([[60, 10, 20], [40, 10, 20], [80, 0, 0], [30, 0, 0]], dtype=np.float32),
        model="toy",
    )


class RankParamsTests(unittest.TestCase):
    def test_defaults_match_old_behaviour(self) -> None:
        index = toy_index()
        q, lab = unit([0.5, 1, 0]), np.array([75.0, 0, 0])
        for mode in ("hard", "soft", "off", "auto"):
            for family in ("plaster", "wood", "stone", None):
                a = rank(index, q, lab, family, category_mode=mode)
                b = rank(index, q, lab, family, category_mode=mode, params=RankParams())
                self.assertEqual(a, b)

    def test_params_change_the_ranking(self) -> None:
        index = toy_index()
        q, lab = unit([0.2, 1, 0]), np.array([72.0, 0, 0])  # looks like M-1, colour nearer S-1
        self.assertEqual(rank(index, q, lab, "plaster", category_mode="auto")[0].code, "S-1")
        big_soft = RankParams(soft_bonus=0.0)
        self.assertEqual(rank(index, q, lab, "plaster", category_mode="auto", params=big_soft)[0].code, "M-1")
        hard_plaster = RankParams(family_mode={})
        top = rank(index, q, lab, "plaster", category_mode="auto", params=hard_plaster)
        self.assertEqual([m.code for m in top], ["S-1"])  # hard filter: solid colours only


class MetricTests(unittest.TestCase):
    def test_mrr_uses_best_rank_per_named_decor(self) -> None:
        box = (0.0, 0.0, 1000.0, 1000.0)
        r1 = mp.PhotoResult(
            1, "a", "m", "auto", ("X",), (mp.SurfaceMatch("wood", box, ("A", "B", "X"), (0,) * 3),)
        )
        r2 = mp.PhotoResult(
            1, "b", "m", "auto", ("X",), (mp.SurfaceMatch("wood", box, ("A", "X"), (0,) * 2),)
        )
        r3 = mp.PhotoResult(2, "c", "m", "auto", ("Y",), (mp.SurfaceMatch("wood", box, ("A",), (0,)),))
        self.assertEqual(mp.best_ranks([r1, r2, r3]), {(1, "X"): 2})
        self.assertAlmostEqual(mp.mrr([r1, r2, r3]), (1 / 2 + 0) / 2)

    def test_prompt_dir_keeps_default_layout(self) -> None:
        self.assertEqual(mp.prompt_dir(mp.DEFAULT_PROMPT).name, "qwen-qwen3-vl-235b-a22b-instruct")
        self.assertEqual(mp.prompt_dir(mp.DEFAULT_PROMPT, "qwen/qwen4-max").name, "qwen-qwen4-max")
        self.assertEqual(
            mp.prompt_dir(Path("x/surface_list_v2-small.md")).name, "prompt-surface_list_v2-small"
        )


class TuneRankTests(unittest.TestCase):
    def cache(self, tmp: Path) -> Path:
        e1, e2 = unit([1, 0.1, 0]), unit([0.2, 1, 0])
        labs = np.repeat(np.array([[[60, 10, 20]], [[72, 0, 0]]], dtype=np.float64), 5, axis=1)
        rows = [
            (10, "a.jpg", 0, ("wood", (0, 0, 1, 1), e1, labs[0][2]), labs[0]),
            (10, "a.jpg", 1, ("plaster", (0, 0, 1, 1), e2, labs[1][2]), labs[1]),
        ]
        path = tmp / "crops.npz"
        mp.save_crop_cache(path, rows)
        return path

    def test_cache_round_trip_and_metrics(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            crops, strengths = tr.load_crops(self.cache(Path(d)))
        self.assertEqual([(c.project, c.photo, c.surface, c.family) for c in crops],
                         [(10, "a.jpg", 0, "wood"), (10, "a.jpg", 1, "plaster")])  # fmt: skip
        self.assertEqual(strengths, mp.LIGHTING_STRENGTHS)
        index = toy_index()
        results = tr.photo_results(crops, index, {10: ("W-1", "M-1")}, tr.DEFAULT, strengths)
        m = tr.metrics(results)
        self.assertEqual(m.recall5, 1.0)  # both named decors appear somewhere in the top 5
        self.assertEqual(m.hit5, 1.0)
        self.assertAlmostEqual(m.mrr, (1 + 1 / 2) / 2)  # M-1 is 2nd for "plaster": S-1 gets the head start

    def test_search_only_moves_when_it_helps(self) -> None:
        flat = tr.Metrics(0.5, 0.5, 0.5, 0.5)
        self.assertEqual(tr.search(lambda c: flat), tr.DEFAULT)
        better = tr.search(lambda c: replace(flat, mrr=0.9) if c.params.soft_bonus == 0.0 else flat)
        self.assertEqual(better.params.soft_bonus, 0.0)
        self.assertEqual(tr.diff(better), ["`soft_bonus`: 0.1 → 0.0"])

    def test_ratings_check(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            crops, strengths = tr.load_crops(self.cache(Path(d)))
        index = toy_index()
        top_wood = [m.code for m in tr.rank_crop(crops[0], index, tr.DEFAULT, strengths, 5)]
        ratings = [
            {
                "project": 10,
                "photo": "a.jpg",
                "surface": 0,
                "mode": "soft",
                "rating": "good",
                "top5": top_wood,
            },
            {
                "project": 10,
                "photo": "a.jpg",
                "surface": 1,
                "mode": "soft",
                "rating": "wrong",
                "top5": ["Q", "R"],
            },
            {
                "project": 99,
                "photo": "z.jpg",
                "surface": 0,
                "mode": "soft",
                "rating": "good",
                "top5": ["W-1"],
            },
        ]
        out = tr.ratings_check(ratings, crops, index, tr.DEFAULT, strengths)
        self.assertEqual(out, {"good kept": (1, 1), "wrong changed": (1, 1)})

    def test_render_mentions_verdict(self) -> None:
        m = tr.Metrics(0.4, 0.75, 0.8, 0.41)
        text = tr.render([("Defaults (today)", m)], [], "keep today's defaults", None)
        self.assertIn("same as defaults", text)
        self.assertIn("keep today's defaults", text)
        self.assertIs(DEFAULT_PARAMS, tr.DEFAULT.params)


class GroupTests(unittest.TestCase):
    def test_merges_near_identical_same_category_groups_only(self) -> None:
        oak = unit([1, 0, 0])
        surfaces = [
            GroupInput("wood", "A", oak),
            GroupInput("wood", "B", unit([1, 0.05, 0])),  # same oak, split by the vision model
            GroupInput("stone", "C", unit([1, 0.02, 0])),  # looks alike but a different category
            GroupInput("wood", "D", unit([0, 1, 0])),  # a different wood
        ]
        groups = group_surfaces(surfaces, 0.92)
        self.assertEqual([g.members for g in groups], [(0, 1), (2,), (3,)])
        self.assertEqual(group_labels(surfaces, 1.01), ["g0", "g1", "g2", "g3"])

    def test_merge_agreement_and_best_threshold(self) -> None:
        box_a, box_b = (0.0, 0.0, 500.0, 1000.0), (500.0, 0.0, 1000.0, 1000.0)
        labels = [evaluate.Label(box_a, ("wood",), "A"), evaluate.Label(box_b, ("wood",), "A")]
        preds = [evaluate.Pred(box_a, "wood", "A"), evaluate.Pred(box_b, "wood", "B")]
        embs = np.stack([unit([1, 0, 0]), unit([1, 0.3, 0])])  # cosine ~0.958
        photos = [(labels, preds, embs)]
        self.assertEqual(tune_merge.agreement(photos, 0.95), (1, 1))
        self.assertEqual(tune_merge.agreement(photos, 0.97), (0, 1))
        scores = {0.9: (1, 1), 0.92: (1, 1), 0.97: (0, 1)}
        self.assertEqual(tune_merge.best_threshold(scores, current=0.92), 0.92)
        self.assertIn("**best**", tune_merge.render(scores, 0.92))


if __name__ == "__main__":
    unittest.main()
