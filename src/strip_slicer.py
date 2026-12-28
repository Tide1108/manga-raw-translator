# -*- coding: utf-8 -*-
"""Local webtoon / long-strip image slicer (pure image processing, zero network).

Automatically detects long vertical strips (height > target_h * 1.8) and slices them at
clean white gutters near each target page boundary (or exact fixed tile boundaries when
the strip matches a known page-tile width/height multiple). Normal single pages are
passed through unchanged.
"""
import os
from pathlib import Path

import cv2
import numpy as np


def find_cut_y(strip_gray, target_y, search_lo, search_hi):
    """Find midpoint of a continuous white gutter band near target_y, else lowest-ink row."""
    H = strip_gray.shape[0]
    lo = max(20, search_lo, target_y - 170)
    hi = min(H - 20, search_hi, target_y + 170)
    white_row = (strip_gray < 205).mean(axis=1) < 0.004
    s0, s1 = max(0, lo - 30), min(H, hi + 30)
    runs = []
    st = None
    for y in range(s0, s1):
        if white_row[y] and st is None:
            st = y
        if not white_row[y] and st is not None:
            if y - st >= 16:
                runs.append((st, y))
            st = None
    if st is not None and s1 - st >= 16:
        runs.append((st, s1))
    cands = []
    for a, b in runs:
        mid = (a + b) // 2
        if lo <= mid <= hi:
            score = abs(mid - target_y) - min(b - a, 60) * 0.4
            cands.append((score, mid))
    if cands:
        cands.sort()
        return cands[0][1]
    best_y, best_score = target_y, 1e18
    for y in range(lo, hi):
        row = strip_gray[y]
        dark_frac = float((row < 220).mean())
        mad = float(np.mean(np.abs(row.astype(np.float32) - np.median(row))))
        score = dark_frac * 40.0 + mad + abs(y - target_y) * 0.02
        if score < best_score:
            best_score, best_y = score, y
    return best_y


def detect_exact_page_unit(h, w, target_h=1600):
    """Detect exact fixed-size tile stacks (1120x1600 or 800x1143 within +/-8% width).

    Width tolerance prevents misidentifying arbitrary widths whose height happens to be a multiple.
    """
    for unit_h, unit_w in ((1600, 1120), (1143, 800)):
        n = h // unit_h
        if unit_h > 0 and n >= 5 and h % unit_h == 0:
            if abs(w - unit_w) / float(unit_w) <= 0.08:
                return unit_h, n
    return None, 0


def compute_cut_bounds(bgr, target_h=1600):
    """Compute [y0, y1] vertical spans for slicing a BGR image (returns [[0, h]] for normal pages)."""
    h, w = bgr.shape[:2]
    if h <= target_h * 1.8:
        return [(0, h)]
    unit, n_exact = detect_exact_page_unit(h, w, target_h=target_h)
    if unit is not None and (target_h == 1600 or target_h == unit):
        return [(k * unit, (k + 1) * unit) for k in range(n_exact)]
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    y = 0
    cuts = []
    while h - y > target_h * 1.6:
        ty = y + target_h
        cy = find_cut_y(gray, ty, y + int(target_h * 0.75), min(h - 100, y + int(target_h * 1.25)))
        if cy <= y + 200:
            break
        cuts.append(cy)
        y = cy
    bounds = [0] + cuts + [h]
    if len(bounds) >= 3 and (bounds[-1] - bounds[-2]) < target_h * 0.6:
        bounds.pop(-2)
    return [(a, b) for a, b in zip(bounds[:-1], bounds[1:])]


def expand_strip_images(files, work_dir, target_h=1600, log_fn=print):
    """Given an ordered list of image file Paths, return ordered list of image Paths after slicing long strips.

    Sliced pages are written as PNG files into work_dir (preserving top-to-bottom and cross-file order).
    """
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    out = []
    total_slices = 0
    for f in files:
        f = Path(f)
        try:
            bgr = cv2.imdecode(np.fromfile(str(f), dtype=np.uint8), cv2.IMREAD_COLOR)
        except Exception:
            bgr = None
        if bgr is None:
            out.append(f)
            continue
        spans = compute_cut_bounds(bgr, target_h=target_h)
        if len(spans) == 1:
            out.append(f)
        else:
            for j, (a, b) in enumerate(spans):
                dest = work_dir / f'slice_{len(out) + 1:05d}.png'
                cv2.imencode('.png', bgr[a:b])[1].tofile(str(dest))
                out.append(dest)
                total_slices += 1
            log_fn(f'[自动切图] {f.name} ({bgr.shape[1]}x{bgr.shape[0]}) -> 切成 {len(spans)} 页')
    if total_slices:
        log_fn(f'[自动切图] 长条切分共展开出 {total_slices} 个单页，总页数 {len(out)}')
    return out
