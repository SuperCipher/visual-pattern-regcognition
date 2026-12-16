"""Group surfaces that use the same material. Python twin of web/src/match/group.ts.

1. The vision model labels each surface with a material group ("A", "B", ...).
2. Groups it split but that look the same are merged: same decor category and mean embeddings
   with cosine >= merge_cosine (greedy, most similar pair first).
Used by experiments/tune_merge.py to pick MERGE_COSINE; keep the two files in step.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from matcher.rank import FAMILY_TO_CATEGORY

MERGE_COSINE = 0.80  # tuned 2026-12: 83-86% -> 93-94% same-material agreement on two Qwen runs


@dataclass(frozen=True)
class GroupInput:
    family: str
    material_group: str
    embedding: np.ndarray  # L2-normalised


@dataclass(frozen=True)
class Group:
    members: tuple[int, ...]
    family: str
    embedding: np.ndarray


def _summarise(surfaces: Sequence[GroupInput], members: Sequence[int]) -> Group:
    mean = np.sum([surfaces[i].embedding for i in members], axis=0)
    counts = Counter(surfaces[i].family for i in members)
    family = max(counts, key=lambda f: counts[f])  # Counter keeps first-seen order on ties
    return Group(tuple(members), family, mean / max(float(np.linalg.norm(mean)), 1e-12))


def _category(family: str) -> str:
    return FAMILY_TO_CATEGORY.get(family, f"family:{family}")


def group_surfaces(surfaces: Sequence[GroupInput], merge_cosine: float = MERGE_COSINE) -> list[Group]:
    by_label: dict[str, list[int]] = {}
    for i, s in enumerate(surfaces):
        by_label.setdefault(s.material_group or f"#{i}", []).append(i)
    groups = [_summarise(surfaces, m) for m in by_label.values()]
    while True:
        best: tuple[int, int, float] | None = None
        for a in range(len(groups)):
            for b in range(a + 1, len(groups)):
                if _category(groups[a].family) != _category(groups[b].family):
                    continue
                c = float(groups[a].embedding @ groups[b].embedding)
                if c >= merge_cosine and (best is None or c > best[2]):
                    best = (a, b, c)
        if best is None:
            break
        a, b, _ = best
        merged = _summarise(surfaces, sorted(groups[a].members + groups[b].members))
        groups = [g for i, g in enumerate(groups) if i not in (a, b)] + [merged]
    return sorted(groups, key=lambda g: g.members[0])


def group_labels(surfaces: Sequence[GroupInput], merge_cosine: float = MERGE_COSINE) -> list[str]:
    """Per surface, an id of the group it ended up in (for scoring against hand labels)."""
    out = [""] * len(surfaces)
    for n, g in enumerate(group_surfaces(surfaces, merge_cosine)):
        for i in g.members:
            out[i] = f"g{n}"
    return out
