# -*- coding: utf-8 -*-
"""typeset_core pure logic (requires numpy + opencv-python-headless, no models)."""
import numpy as np
import pytest

pytest.importorskip("cv2", reason="typeset_core imports cv2")

import typeset_core as tc
from v8_tokenize import segment_units


@pytest.mark.parametrize("src,dst", sorted(tc.VMAP_TABLE.items()))
def test_vmap_table_entries(src, dst):
    assert src.translate(tc.VMAP) == dst


def test_vmap_full_string_translation():
    raw = "…—“”（）「」『』‘’"
    expected = "".join(tc.VMAP_TABLE[ch] for ch in raw)
    assert raw.translate(tc.VMAP) == expected
    # Ordinary characters are untouched.
    assert "中文abc".translate(tc.VMAP) == "中文abc"


def test_boundary_penalty_rules():
    assert tc.boundary_penalty(["我们"], 0) == 0
    assert tc.boundary_penalty(["我们"], 5) == 0
    # Opening quote left dangling at column end is heavily penalized.
    assert tc.boundary_penalty(["他说“", "你好”"], 1) >= 200
    # BAD_END / BAD_START single-character unit gets PEN.
    assert tc.boundary_penalty(["和", "小明"], 1) >= tc.PEN
    assert tc.boundary_penalty(["你", "是"], 1) >= tc.PEN
    # Sentence-final punctuation on previous column end lowers penalty slightly.
    assert tc.boundary_penalty(["你好。", "明天"], 1) == -4
    assert tc.boundary_penalty(["你好，", "明天"], 1) == -2


def test_best_partition_balanced_and_respects_hard_rules():
    text = "我们明天再说吧"
    cols = tc.best_partition(segment_units(text), len(text), 2, 6)
    assert cols is not None
    assert len(cols) == 2
    assert "".join(cols) == text
    assert all(cols)
    assert all(not col[0] in tc._NO_COL_START for col in cols)

    # Ellipsis run must stay intact (never split between columns).
    text2 = "等等……然后走了"
    cols2 = tc.best_partition(segment_units(text2), len(text2), 2, 6)
    assert cols2 == ["等等……", "然后走了"]

    # Column length cap R cannot be violated.
    assert tc.best_partition(["这是一个非常非常长的句子啊"], 15, 2, 3) is None
    # Too few characters for c columns, or invalid c.
    assert tc.best_partition(["你好"], 2, 3, 5) is None
    assert tc.best_partition(["你好"], 2, 0, 5) is None


def test_split_hlines_balanced_punctuation_and_invalid():
    lines = tc._split_hlines("你好，世界！今天天气很好。", 2)
    assert lines is not None
    assert len(lines) == 2 and all(lines)
    assert "".join(lines) == "你好，世界！今天天气很好。"
    assert lines[0].endswith("！")  # prefers breaking after punctuation

    assert tc._split_hlines("你好", 1) == ["你好"]
    assert tc._split_hlines("你好", 0) is None
    assert tc._split_hlines("你好", 3) is None


def test_find_placement_and_ellipse_mask():
    safe = np.ones((100, 100), dtype=bool)
    region = (10, 10, 90, 90)
    alpha = np.ones((20, 20), dtype=bool)

    pos = tc.find_placement(alpha, region, safe)
    assert pos is not None
    x, y = pos
    assert 10 <= x and x + 20 <= 90
    assert 10 <= y and y + 20 <= 90

    # Degenerate region and oversized block return None.
    assert tc.find_placement(alpha, (10, 10, 10, 50), safe) is None
    assert tc.find_placement(np.ones((95, 95), bool), region, safe) is None

    reg, mask = tc.ellipse_mask_for_region((100, 100), (0, 0, 100, 100), inset_px=10)
    assert reg == [10, 10, 90, 90]
    assert mask.shape == (100, 100)
    assert mask.dtype == bool
    assert mask[50, 50]
    assert not mask[0, 0]
    assert not mask[10, 10]  # outside ellipse even though inside bounding box
