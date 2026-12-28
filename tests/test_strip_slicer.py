import shutil
# -*- coding: utf-8 -*-
"""Offline unit tests for local long-strip auto-slicing (synthetic images, zero network)."""
import sys
from pathlib import Path

import pytest

cv2 = pytest.importorskip('cv2')
np = pytest.importorskip('numpy')
Image = pytest.importorskip('PIL.Image')

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / 'src') not in sys.path:
    sys.path.insert(0, str(ROOT / 'src'))

import strip_slicer  # noqa: E402
import local_source  # noqa: E402


def test_exact_tile_stack_sliced_at_page_boundaries():
    bgr = np.full((1600 * 5, 1120, 3), 240, dtype=np.uint8)
    # Paint dark bands away from exact tile edges
    for k in range(5):
        bgr[k * 1600 + 300:k * 1600 + 900, 200:800] = 40
    bounds = strip_slicer.compute_cut_bounds(bgr, target_h=1600)
    assert len(bounds) == 5
    assert bounds[0] == (0, 1600) and bounds[-1] == (6400, 8000)


def test_gutter_cutting_and_short_tail_merge():
    # 3 tiles of 1600 + 2 white gutters of 60 + short trailing 600px (<0.6*1600=960 -> merged)
    w, tile, gut = 900, 1600, 60
    total_h = tile * 3 + gut * 2 + 600
    canvas = np.full((total_h, w), 255, dtype=np.uint8)
    y = 0
    for _ in range(3):
        canvas[y:y + tile] = 180  # non-white content block
        canvas[y:y + tile][::50] = 60  # dark strokes so gutter search must find white bands
        y += tile + gut
    # y is now start of trailing 600px area (non-gutter content)
    canvas[y:] = 160
    canvas = cv2.cvtColor(canvas, cv2.COLOR_GRAY2BGR)
    bounds = strip_slicer.compute_cut_bounds(canvas, target_h=tile)
    assert len(bounds) == 3  # trailing 600px merged into last page rather than making tiny page
    # First cut should land inside the first white gutter band [1600, 1660]
    assert 1600 <= bounds[0][1] <= 1660
    # Bounds continuous & cover full image
    assert bounds[0][0] == 0 and bounds[-1][1] == total_h
    for i in range(len(bounds) - 1):
        assert bounds[i][1] == bounds[i + 1][0]


def test_single_page_not_sliced():
    bgr = np.full((1600, 1125, 3), 200, dtype=np.uint8)
    assert strip_slicer.compute_cut_bounds(bgr) == [(0, 1600)]


def test_normalize_pages_mixes_strips_and_pages_without_modifying_source(tmp_path):
    src_dir = tmp_path / 'raw'
    out_dir = tmp_path / 'normalized'
    src_dir.mkdir()
    # Two 1600x1600-tile strips (5 tiles each -> exact 10 pages) + 1 normal page = 11 pages total
    from PIL import Image as PILImage
    s1 = tmp_path / 'long_a.png'
    s2 = tmp_path / 'long_b.png'
    Image.fromarray(np.full((1600 * 5, 1120), 230, dtype=np.uint8)).save(s1)
    Image.fromarray(np.full((1600 * 5, 1120), 210, dtype=np.uint8)).save(s2)
    PILImage.fromarray(np.full((1600, 1125), 250, dtype=np.uint8)).save(src_dir / 'normal.png')
    shutil.copy2(s1, src_dir / 'a_strip.png')
    shutil.copy2(s2, src_dir / 'b_strip.png')

    before_hashes = {p.name: p.read_bytes() for p in src_dir.iterdir()}
    res = local_source.normalize_pages(src_dir, out_dir, auto_slice=True)
    assert res['pages'] == 11
    out_names = sorted(p.name for p in out_dir.glob('*.png'))
    assert out_names == [f'{i:02d}.png' for i in range(1, 12)]
    # a_strip (230 brightness) comes before b_strip (210 brightness) naturally
    p1 = np.asarray(PILImage.open(out_dir / '01.png'))
    assert int(np.median(p1)) == 230
    p6 = np.asarray(PILImage.open(out_dir / '06.png'))
    assert int(np.median(p6)) == 210
    # Source strips untouched
    assert {p.name: p.read_bytes() for p in src_dir.iterdir()} == before_hashes
