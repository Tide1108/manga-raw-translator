# -*- coding: utf-8 -*-
"""Shared vertical/horizontal text rendering and placement core used by BOTH layout and QA."""
import math
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont

VMAP_TABLE = {
    '…': '︙', '—': '︱', '“': '﹃', '”': '﹄', '‘': '﹁', '’': '﹂',
    '（': '︵', '）': '︶', '『': '﹃', '』': '﹄', '「': '﹁', '」': '﹂',
}
VMAP = str.maketrans(VMAP_TABLE)
SMALL_PUNCT = '，、。．'

BAD_END = set('而但被把将和与或及在是这那之不没很更最又也还都就个比用少')
BAD_START = set('是的有不没这那很更最又也还都就个来去后')
PEN = 14

_FONT_CACHE = {}
PROTECTED_UNITS = set()


def load_font(fontpath, size, variation=None):
    key = (fontpath, int(size), variation)
    if key not in _FONT_CACHE:
        f = ImageFont.truetype(fontpath, int(size))
        if variation:
            f.set_variation_by_name(variation)
        _FONT_CACHE[key] = f
    return _FONT_CACHE[key]


def make_block(columns_raw, size, fontpath, color=(0, 0, 0, 255), stroke_width=0,
               horizontal=False, variation=None, stroke_color=None):
    """Render text and return (cropped RGBA block, tight bool alpha array).

    For vertical: columns_raw is list of columns in raw Chinese (col 0 = rightmost).
    For horizontal: columns_raw is list of lines (top->bottom), usually 1 line.
    """
    size = int(size)
    sw = int(stroke_width)
    sc = tuple(stroke_color) if stroke_color is not None else (0, 0, 0, 255)
    font = load_font(fontpath, size, variation if fontpath and ('NotoSerif' in fontpath or 'VF' in fontpath) else None)
    pad = 8 + sw + 2

    if horizontal:
        step_y = int(round(size * 1.28))
        # measure max width
        widths = []
        tmp = Image.new('L', (10, 10))
        d0 = ImageDraw.Draw(tmp)
        for line in columns_raw:
            bb = d0.textbbox((0, 0), line, font=font, stroke_width=sw)
            widths.append(bb[2] - bb[0])
        maxw = max(widths) if widths else size
        W = maxw + 2 * pad + 8
        H = len(columns_raw) * step_y + 2 * pad
        im = Image.new('RGBA', (W, H), (0, 0, 0, 0))
        d = ImageDraw.Draw(im)
        for li, line in enumerate(columns_raw):
            if sw > 0:
                # Draw full-strength halo silhouette first, then pure glyph fill on top so
                # stroke_width never eats into the inner glyph strokes.
                d.text((pad, pad + li * step_y), line, font=font, fill=sc, anchor='la',
                       stroke_width=sw, stroke_fill=sc)
                d.text((pad, pad + li * step_y), line, font=font, fill=color, anchor='la',
                       stroke_width=0)
            else:
                d.text((pad, pad + li * step_y), line, font=font, fill=color, anchor='la',
                       stroke_width=0)
    else:
        disp_cols = [c.translate(VMAP) for c in columns_raw]
        # Vertical char pitch is compact; horizontal column pitch is wider so the eye
        # groups glyphs into top-to-bottom columns instead of reading interleaved rows.
        step_y = int(round(size * 1.08))
        step_x = int(round(size * 1.40))
        nc = len(disp_cols)
        nr = max(len(c) for c in disp_cols) if disp_cols else 1
        W = nc * step_x + 2 * pad
        H = nr * step_y + 2 * pad
        im = Image.new('RGBA', (W, H), (0, 0, 0, 0))
        d = ImageDraw.Draw(im)
        for ci, c in enumerate(disp_cols):
            col = nc - 1 - ci  # right to left
            x_c = col * step_x + step_x / 2 + pad
            ri = 0
            while ri < len(c):
                ch = c[ri]
                if ch == '︱':
                    rj = ri
                    while rj + 1 < len(c) and c[rj + 1] == '︱':
                        rj += 1
                    y0 = ri * step_y + pad
                    y1 = (rj + 1) * step_y + pad
                    lw = max(2, int(round(size * 0.08)))
                    if sw > 0:
                        d.line([(x_c, y0), (x_c, y1)], fill=sc, width=lw + 2 * sw)
                    d.line([(x_c, y0), (x_c, y1)], fill=color, width=lw)
                    ri = rj + 1
                    continue
                y = ri * step_y + step_y / 2 + pad
                x = x_c
                if ch in SMALL_PUNCT:
                    x += step_x * 0.18
                    y -= step_y * 0.22
                if sw > 0:
                    d.text((x, y), ch, font=font, fill=sc, anchor='mm',
                           stroke_width=sw, stroke_fill=sc)
                    d.text((x, y), ch, font=font, fill=color, anchor='mm', stroke_width=0)
                else:
                    d.text((x, y), ch, font=font, fill=color, anchor='mm', stroke_width=0)
                ri += 1

    arr = np.array(im)
    a = arr[:, :, 3] > 0
    if not a.any():
        return im, np.zeros((1, 1), bool)
    ys, xs = np.where(a)
    x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
    crop = im.crop((x0, y0, x1, y1))
    return crop, a[y0:y1, x0:x1].copy()


def find_placement(A, region, safe, anchor=None):
    rx1, ry1, rx2, ry2 = [int(v) for v in region]
    if rx2 <= rx1 or ry2 <= ry1:
        return None
    m = safe[ry1:ry2, rx1:rx2]
    ah, aw = A.shape
    mh, mw = m.shape
    if ah > mh or aw > mw:
        return None
    res = cv2.matchTemplate((~m).astype(np.float32), A.astype(np.float32), cv2.TM_CCORR)
    ys, xs = np.where(res < 0.5)
    if len(xs) == 0:
        return None
    if anchor is None:
        tx, ty = (mw - aw) / 2.0, (mh - ah) / 2.0
    else:
        tx, ty = anchor[0] - rx1 - aw / 2.0, anchor[1] - ry1 - ah / 2.0
        # blend toward center slightly if anchor is far outside region
        cx0, cy0 = (mw - aw) / 2.0, (mh - ah) / 2.0
        tx = min(max(tx, 0.0), mw - aw) * 0.7 + cx0 * 0.3
        ty = min(max(ty, 0.0), mh - ah) * 0.7 + cy0 * 0.3
    i = int(np.argmin((xs - tx) ** 2 + (ys - ty) ** 2))
    return int(rx1 + xs[i]), int(ry1 + ys[i])


def boundary_penalty(units, i):
    if i <= 0 or i >= len(units):
        return 0
    pen = 0
    if units[i - 1][-1] in '『「“‘' or units[i][0] in '』」”’':
        pen += 200
    if len(units[i - 1]) == 1 and units[i - 1][-1] in BAD_END:
        pen += PEN
    if len(units[i]) == 1 and units[i][0] in BAD_START:
        pen += PEN
    if units[i - 1][-1] in '。！？':
        pen -= 4
    elif units[i - 1][-1] == '，':
        pen -= 2
    return pen


def _best_partition_tokens(units, text_len, c, R):
    """Original token-boundary-only partition (fallback safety net)."""
    m = len(units)
    if c < 1 or c > m:
        return None
    cum = [0]
    for u in units:
        cum.append(cum[-1] + len(u))
    target = text_len / c
    INF = 1e18
    dp = [[INF] * (m + 1) for _ in range(c + 1)]
    par = [[-1] * (m + 1) for _ in range(c + 1)]
    dp[0][0] = 0.0
    for k in range(1, c + 1):
        for i in range(k, m + 1):
            for j in range(k - 1, i):
                if dp[k - 1][j] == INF:
                    continue
                l = cum[i] - cum[j]
                if l < 1 or l > R:
                    continue
                cost = (l - target) ** 2
                if i < m:
                    cost += boundary_penalty(units, i)
                val = dp[k - 1][j] + cost
                if val < dp[k][i]:
                    dp[k][i] = val
                    par[k][i] = j
    if dp[c][m] == INF:
        return None
    cuts, i = [], m
    for k in range(c, 0, -1):
        j = par[k][i]
        cuts.append(j)
        i = j
    cuts = cuts[::-1] + [m]
    return [''.join(units[a:b]) for a, b in zip(cuts[:-1], cuts[1:])]


_NO_COL_START = set('，。！？、：；”’」』）)的了着吗呢吧')
_PUNCT_ONLY_STRIP = '…—～。！？、，・'


def best_partition(units, text_len, c, R, allow_punct_col=False):
    """Character-position DP with soft intra-word cuts.

    Hard rules (unless allow_punct_col fallback):
      - never split a '……' or '——' run in half;
      - never start a column with closing punctuation;
      - never emit a column made solely of ellipsis/punctuation (when text has real words).
    Returns None if no such partition fits (caller then tries smaller size / more columns).
    """
    text = ''.join(units)
    n = len(text)
    m = len(units)
    if c < 1 or n == 0 or n < c:
        return None

    INF = 1e18
    pos_pen = [28.0] * (n + 1)
    pos_pen[0] = 0.0
    pos_pen[n] = 0.0
    forbid = set()

    # 1) segment_units token boundary costs
    idx = 0
    for ti, u in enumerate(units):
        idx += len(u)
        if 0 < idx < n:
            bp = float(boundary_penalty(units, ti + 1))
            if text[idx - 1].isalnum() and text[idx] in '上下':
                bp += 22.0
            pos_pen[idx] = bp

    # 2) True jieba word spans: intra-word cuts get strong penalty (max, never overwritten by boundary)
    import jieba as _jieba
    spans = []
    off = 0
    for w in _jieba.lcut(text):
        if not w:
            continue
        spans.append((off, off + len(w)))
        off += len(w)
    if off != n:
        spans = [(i, i + 1) for i in range(n)]

    prot_list = [w for w in PROTECTED_UNITS if len(w) >= 2]
    for a, b in spans:
        wlen = b - a
        w = text[a:b]
        w_prot = w in PROTECTED_UNITS or any(pw in w for pw in prot_list)
        for p in range(a + 1, b):
            ch_l, ch_r = text[p - 1], text[p]
            if w_prot or ch_r in _NO_COL_START or (ch_l in '…—～' and ch_r in '…—～') or (ch_l.isdigit() and ch_r.isdigit()):
                forbid.add(p)
                continue
            pen = 65.0 if wlen == 2 else 55.0
            pen += (0.5 if (p - a) < (b - p) else 0.0)
            pos_pen[p] = max(pos_pen[p], pen)

    # 3) Hard-forbid cuts inside any protected term (even across token boundaries)
    for w in set(prot_list):
        start = text.find(w)
        while start != -1:
            for p in range(start + 1, start + len(w)):
                forbid.add(p)
            start = text.find(w, start + 1)

    # 4) Global hard-forbid rules
    for p in range(1, n):
        ch_l, ch_r = text[p - 1], text[p]
        if (ch_l in '…—～' and ch_r in '…—～') or ch_r in _NO_COL_START or ch_l in '“‘「『（(第' or (ch_l.isdigit() and ch_r.isdigit()):
            forbid.add(p)

    for p in forbid:
        pos_pen[p] = INF

    has_word = bool(text.strip(_PUNCT_ONLY_STRIP))
    target = text_len / c
    INF = 1e18
    dp = [[INF] * (n + 1) for _ in range(c + 1)]
    par = [[-1] * (n + 1) for _ in range(c + 1)]
    dp[0][0] = 0.0
    for k in range(1, c + 1):
        for i in range(k, n + 1):
            if pos_pen[i] >= INF:
                continue
            j_min = max(0, i - R)
            for j in range(j_min, i):
                if dp[k - 1][j] >= INF or pos_pen[j] >= INF:
                    continue
                l = i - j
                seg = text[j:i]
                if has_word and not allow_punct_col and not seg.strip(_PUNCT_ONLY_STRIP):
                    continue
                cost = (l - target) ** 2 + (0.0 if i == n else pos_pen[i])
                if seg[0] in '…—～' and j > 0:
                    cost += 16.0
                # Multi-column layouts where a column mixes leading ellipsis + words push the
                # words down 2 rows relative to adjacent columns -> avoid unless single column.
                if c > 1 and seg.startswith('…') and seg.strip('…'):
                    cost += 55.0
                val = dp[k - 1][j] + cost
                if val < dp[k][i]:
                    dp[k][i] = val
                    par[k][i] = j
    if dp[c][n] >= INF:
        return None
    cuts, i = [], n
    for k in range(c, 0, -1):
        j = par[k][i]
        if j < 0:
            return None
        cuts.append(j)
        i = j
    cuts = cuts[::-1] + [n]
    return [text[a:b] for a, b in zip(cuts[:-1], cuts[1:])]


def auto_layout(text, target, region, safe, fontpath, color=(0, 0, 0, 255), stroke_width=0,
                horizontal=False, variation=None, anchor=None, fixed_size=None, segment_fn=None,
                overrides_cols=None, stroke_color=None):
    """Find best (size, columns_raw, block, A, pos). Returns None if no fit."""
    if horizontal:
        sizes = [fixed_size] if fixed_size else list(range(target, max(12, target - 24) - 1, -1))
        if overrides_cols:
            lines = overrides_cols
            block, A = make_block(lines, fixed_size or target, fontpath, color, stroke_width, True, variation, stroke_color)
            pos = find_placement(A, region, safe, anchor)
            return (fixed_size or target, lines, block, A, pos) if pos is not None else None
        max_lines = min(3, max(1, len(text) // 7))
        best, best_score = None, 1e18
        for size in sizes:
            if best is not None and (target - size) * 2.0 > best_score:
                break
            for nlines in range(1, max_lines + 1):
                lines = [text] if nlines == 1 else _split_hlines(text, nlines)
                if not lines or len(lines) != nlines or any(not ln for ln in lines):
                    continue
                block, A = make_block(lines, size, fontpath, color, stroke_width, True, variation, stroke_color)
                pos = find_placement(A, region, safe, anchor)
                if pos is not None:
                    lens = [len(x) for x in lines]
                    imb = sum((l - len(text) / nlines) ** 2 for l in lens)
                    score = (target - size) * 2.0 + (nlines - 1) * 7.0 + imb * 0.4
                    if score < best_score:
                        best = (size, lines, block, A, pos)
                        best_score = score
        if best is not None:
            return best
        return None

    units = segment_fn(text) if segment_fn else list(text)
    L = len(text.replace(' ', ''))
    best, best_score = None, 1e18

    if overrides_cols is not None:
        size = fixed_size or target
        block, A = make_block(overrides_cols, size, fontpath, color, stroke_width, False, variation, stroke_color)
        pos = find_placement(A, region, safe, anchor)
        if pos is not None:
            return size, overrides_cols, block, A, pos

    min_size = fixed_size if fixed_size else max(12 if target < 20 else 14, target - 24)
    sizes = [fixed_size] if fixed_size else list(range(target, min_size - 1, -1))
    for size in sizes:
        if best is not None and (target - size) * 3.0 > best_score:
            break
        step_y = int(round(size * 1.08))
        step_x = int(round(size * 1.40))
        rh = region[3] - region[1] - 4
        rw = region[2] - region[0] - 4
        R = max(1, rh // step_y)
        cmin = max(1, math.ceil(L / max(1, R)))
        cmax = min(L, max(cmin, max(1, int(rw // max(1, step_x)))))
        for c in range(cmin, cmax + 1):
            r_min_c = max(1, math.ceil(L / c))
            r_floor = max(r_min_c, R - 4)
            for r_try in range(R, r_floor - 1, -1):
                cols_raw = best_partition(units, L, c, r_try)
                if cols_raw is None:
                    continue
                block, A = make_block(cols_raw, size, fontpath, color, stroke_width, False, variation, stroke_color)
                pos = find_placement(A, region, safe, anchor)
                if pos is not None:
                    one_row = sum(1 for x in cols_raw if len(x.strip(_PUNCT_ONLY_STRIP)) == 1)
                    bad_ell = sum(1 for x in cols_raw if x.startswith('…') and x.strip('…')) if c > 1 else 0
                    imb = sum((len(x) - L / c) ** 2 for x in cols_raw)
                    long_col = sum(max(0, len(x) - 9) for x in cols_raw)
                    only_dots = sum(1 for x in cols_raw if x and not x.strip('…'))
                    score = (target - size) * 3.0 + long_col * 12.0 + c * 2.0 + one_row * 14 + bad_ell * 42 + only_dots * 70 + imb * 0.5 + (R - r_try) * 0.5
                    if score < best_score:
                        best = (size, cols_raw, block, A, pos)
                        best_score = score
                    break
    if best is not None:
        return best

    # Safety fallback: if strict non-punctuation-column DP found no fit, fall back to token-only DP
    for size in sizes:
        step_y = int(round(size * 1.08))
        step_x = int(round(size * 1.40))
        rh = region[3] - region[1] - 4
        rw = region[2] - region[0] - 4
        R = max(1, rh // step_y)
        cmin = max(1, math.ceil(L / max(1, R)))
        cmax = min(len(units), max(cmin, max(1, int(rw // max(1, step_x)))))
        for c in range(cmin, cmax + 1):
            cols_raw = _best_partition_tokens(units, L, c, R)
            if cols_raw is None:
                continue
            has_w = bool(text.strip(_PUNCT_ONLY_STRIP))
            if has_w and any(not col.strip(_PUNCT_ONLY_STRIP) for col in cols_raw):
                continue
            block, A = make_block(cols_raw, size, fontpath, color, stroke_width, False, variation, stroke_color)
            pos = find_placement(A, region, safe, anchor)
            if pos is not None:
                return size, cols_raw, block, A, pos
    return None


_H_PENALTY_BREAK_AFTER = set('，。！？、；：…—')


def _split_hlines(text, n):
    """Split horizontal caption into n balanced lines, preferring punctuation boundaries."""
    n = int(n)
    L = len(text)
    if n < 1 or n > L:
        return None
    if n == 1:
        return [text]
    target = L / n
    INF = 1e18
    import jieba as _jb
    in_word_cut = [False] * (L + 1)
    offw = 0
    for w in _jb.lcut(text):
        a0, b0 = offw, offw + len(w)
        offw = b0
        for p in range(a0 + 1, b0):
            if 0 < p < L:
                in_word_cut[p] = True
    # dp[k][i] = min cost for first i chars in k lines
    dp = [[INF] * (L + 1) for _ in range(n + 1)]
    par = [[-1] * (L + 1) for _ in range(n + 1)]
    dp[0][0] = 0.0
    for k in range(1, n + 1):
        for i in range(k, L + 1):
            if k < n and i == L:
                continue
            for j in range(k - 1, i):
                if dp[k - 1][j] >= INF or i - j < 1:
                    continue
                if k < n and (L - i) < (n - k):
                    continue
                seg = text[j:i]
                cost = (len(seg) - target) ** 2
                if i < L:
                    if text[i] in _NO_COL_START:
                        cost += 80.0
                    if text[j] in '“‘「『（(':
                        cost += 60.0
                    cost += 4.0 if text[i - 1] in _H_PENALTY_BREAK_AFTER else 16.0
                    if in_word_cut[i]:
                        cost += 45.0
                val = dp[k - 1][j] + cost
                if val < dp[k][i]:
                    dp[k][i] = val
                    par[k][i] = j
    if dp[n][L] >= INF:
        return None
    cuts, i = [], L
    for k in range(n, 0, -1):
        j = par[k][i]
        if j < 0:
            return None
        cuts.append(j)
        i = j
    cuts = cuts[::-1] + [L]
    return [text[a:b] for a, b in zip(cuts[:-1], cuts[1:])]


def ellipse_mask_for_region(shape_hw, bubble_box, inset_px):
    H, W = shape_hw
    x1, y1, x2, y2 = [int(round(v)) for v in bubble_box]
    x1 = max(0, x1 + inset_px); y1 = max(0, y1 + inset_px)
    x2 = min(W, x2 - inset_px); y2 = min(H, y2 - inset_px)
    reg = [x1, y1, x2, y2]
    safe = np.zeros((H, W), np.uint8)
    if x2 > x1 and y2 > y1:
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
        ax, ay = max(2, (x2 - x1) // 2), max(2, (y2 - y1) // 2)
        cv2.ellipse(safe, (cx, cy), (ax, ay), 0, 0, 360, 1, -1)
    return reg, safe.astype(bool)
