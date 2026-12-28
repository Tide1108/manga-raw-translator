# -*- coding: utf-8 -*-
"""字形级紧掩膜 + 背景连续性取样覆盖擦字引擎（v3.2）。

核心机制：
1. 连通域级完整保留/排除（向量化 bincount 统计，快）：
   - 暗字：gp < 110 连通块，按面积、框外像素比、填充率、气泡壁重叠比过滤；保留整块（不切半笔画），
     用拓扑孔洞法只填被内部白区包围的封闭小岛（面积有限，如空心字管内部），绝不外轮廓填充；
     白底气泡并入 (gp<205) 抗锯齿边，避免 Telea 留灰影；非白底光晕按各连通块外环局部中位色决定是否并入。
   - 白字：黑底(<60)阈值 gp>115（小点 min_roi>=3），深灰底 162，其余 192；外环暗像素比例>=0.16 排除白纸底；
     纯黑底(bg_box_med<35)直接掩膜 tight_roi 内 gp>62 的全部亮像素（含浊点、省略号点，零残点）。
2. 气泡壁与保留气泡保护（4-连通拓扑泛洪，不闭合并穿透细泡壁）：
   - 从上下文外边界对 gp>150 做 4-连通泛洪得到泡外白区，接触泡外白区的 gp<178 连通线块即气泡外壁；
   - 擦除掩膜在源头整块排除与气泡壁重叠的字形连通块，不碰泡壁也不切半笔画；
   - ts=False 保留气泡：保护“泡内白连通块 + 其内部封闭墨迹小岛 + 邻近泡壁”（精确圆形/多边形，不是矩形），
     泡外相邻字句笔画完全不受影响；
   - ts=False 保留自由字：按组件质心归属——质心落在活跃擦除 OCR 框内归主句（不保护、由主句整块擦），
     质心在框外归保留方（整块保护，扩 2px）。
3. 覆盖填充：
   - 白底紧掩膜 Telea；非白底优先连续性位移取样 offset（洞内源干净率>=98.5% 硬约束，源外环仅按干净像素计分）
     与局部平面 plane 竞争；纹理复杂或匹配不佳回退 LaMa（仅对较均匀外环做洞口色偏校正）；
   - 掩膜内 100% 新像素，掩膜外零改动（changed_outside_mask == 0）。
"""
import math
import re
import numpy as np
import cv2


def _ell(k):
    k = int(k) | 1
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))


def _outside_white_4conn(g, thr=150):
    pass_b = (g > thr).astype(np.uint8)
    n, lab, _, _ = cv2.connectedComponentsWithStats(pass_b, 4)
    if n <= 1:
        return np.zeros_like(pass_b)
    border = np.unique(np.concatenate([lab[0, :], lab[-1, :], lab[:, 0], lab[:, -1]]))
    border = [int(b) for b in border if b != 0]
    return np.isin(lab, border).astype(np.uint8) if border else np.zeros_like(pass_b)


def _bubble_wall_ring(gp, bubble_box, cx1, cy1):
    """Pure-geometry bubble outline components: dark blobs touching bubble_box rectangle ring (+-4px)."""
    if not bubble_box or len(bubble_box) != 4:
        return np.zeros_like(gp, np.uint8)
    bx1, by1, bx2, by2 = [int(round(v)) for v in bubble_box]
    rx1, ry1, rx2, ry2 = bx1 - cx1, by1 - cy1, bx2 - cx1, by2 - cy1
    Hl, Wl = gp.shape
    ring_band = np.zeros((Hl, Wl), np.uint8)
    # rectangle outline thickness 9 centered on bubble_box edges
    x_a, y_a = max(0, rx1), max(0, ry1)
    x_b, y_b = min(Wl - 1, rx2), min(Hl - 1, ry2)
    if x_b <= x_a or y_b <= y_a:
        return np.zeros_like(gp, np.uint8)
    cv2.rectangle(ring_band, (x_a, y_a), (x_b, y_b), 1, thickness=9)
    # restrict outside strip to within 6px of bb so distant art lines excluded
    dark = (gp < 165).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(dark, 8)
    if n <= 1:
        return np.zeros_like(gp, np.uint8)
    touch = np.bincount(lab[ring_band > 0].ravel(), minlength=n)
    ids = []
    bb_area = max(1, (bx2 - bx1) * (by2 - by1))
    for k in range(1, n):
        ka = int(st[k][4])
        if ka < 12 or int(touch[k]) < max(8, int(0.06 * ka)):
            continue
        if ka > 0.95 * bb_area and st[k][2] > (bx2 - bx1) * 1.05 and st[k][3] > (by2 - by1) * 1.05:
            continue
        ids.append(k)
    if not ids:
        return np.zeros_like(gp, np.uint8)
    wall = np.isin(lab, ids).astype(np.uint8)
    return cv2.dilate(wall, np.ones((3, 3), np.uint8))


def _fill_enclosed_islands(b_u8, max_hole_area=3800):
    b = (b_u8 > 0).astype(np.uint8)
    inv = (1 - b).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(inv, 4)
    if n <= 1:
        return b
    border = set(int(v) for v in np.concatenate([lab[0, :], lab[-1, :], lab[:, 0], lab[:, -1]]))
    areas = st[:, 4]
    mw = np.maximum(st[:, 2], st[:, 3])
    hole_ids = [k for k in range(1, n) if k not in border and int(areas[k]) <= max_hole_area and int(mw[k]) <= 240]
    if not hole_ids:
        return b
    out = b.copy()
    out[np.isin(lab, hole_ids)] = 1
    return out


def _is_white_paper_box(gp, x1c, y1c, x2c, y2c):
    box_g = gp[y1c:y2c, x1c:x2c]
    if box_g.size == 0:
        return False
    raw_med = float(np.median(box_g))
    blur_med = float(np.median(cv2.medianBlur(gp, 21)[y1c:y2c, x1c:x2c]))
    w230 = float((box_g > 230).mean())
    # Mid-grey halftone/hatching pixels (110..225): pure white paper has very few (only stroke AA),
    # while halo_dark text on halftone/hatching has many mid-grey pixels despite dense white halos.
    mid_frac = float(((box_g >= 110) & (box_g <= 225)).mean())
    return blur_med >= 230.0 and (w230 >= 0.20 or raw_med >= 236.0) and mid_frac < 0.16


def _dark_core_components(gp, box_in_ctx, tight_roi, wall_dil=None):
    bx1, by1, bx2, by2 = box_in_ctx
    bw, bh = max(1, bx2 - bx1), max(1, by2 - by1)
    ys, xs = np.where(tight_roi > 0)
    trx1, try1, trx2, try2 = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1) if len(xs) else (bx1, by1, bx2, by2)
    trw, trh = max(1, trx2 - trx1), max(1, try2 - try1)

    dark_bin = (gp < 110).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(dark_bin, 8)
    if n <= 1:
        return np.zeros_like(gp, np.uint8)
    roi_counts = np.bincount(lab[tight_roi > 0].ravel(), minlength=n)
    in_counts = np.bincount(lab[by1:by2, bx1:bx2].ravel(), minlength=n)
    wall_counts = np.bincount(lab[wall_dil > 0].ravel(), minlength=n) if (wall_dil is not None and wall_dil.any()) else np.zeros(n, dtype=np.int64)

    ids = []
    st_l = st.tolist()
    for k in range(1, n):
        roi_n = int(roi_counts[k])
        if roi_n < 7:
            continue
        ka = int(st_l[k][4])
        kw, kh = int(st_l[k][2]), int(st_l[k][3])
        kx, ky = int(st_l[k][0]), int(st_l[k][1])
        in_n = int(in_counts[k])
        out_n = ka - in_n
        fill = ka / max(1.0, float(kw * kh))

        # Reject wall-connected pieces at source
        if wall_dil is not None and int(wall_counts[k]) > 0.20 * max(1, roi_n):
            continue
        # Bubble/frame perimeter loop spanning nearly full tight ROI in BOTH dimensions & extending outside
        if kw > 0.85 * trw and kh > 0.85 * trh and out_n > 0.5 * max(1, in_n):
            continue
        # Reject huge background blobs extending well outside box
        if out_n > 1.7 * max(20, in_n) and (ka > 0.36 * bw * bh or max(kw, kh) > 1.9 * max(bw, bh)):
            continue
        if fill > 0.86 and max(kw, kh) > 0.65 * min(bw, bh) and out_n > 0.45 * max(1, in_n):
            continue
        # Huge perimeter loop enclosing nearly whole text box (frame line loop, not text)
        if kw > 1.1 * bw and kh > 1.1 * bh and fill < 0.20 and out_n > 0.3 * ka and ka > 1800:
            if kx <= bx1 + 4 and ky <= by1 + 4 and (kx + kw) >= bx2 - 4 and (ky + kh) >= by2 - 4:
                continue
        # Long thin panel rules spanning beyond tight box
        if (kw > 1.1 * trw and kh <= 5) or (kh > 1.1 * trh and kw <= 5):
            continue
        # Very large frame/border line extending mostly outside box
        if max(kw, kh) > 2.2 * max(bw, bh) and out_n > in_n and min(kw, kh) < 0.25 * max(kw, kh):
            continue
        ids.append(k)
    if not ids:
        return np.zeros_like(gp, np.uint8)
    return np.isin(lab, ids).astype(np.uint8)


def _white_core_components(gp, box_in_ctx, tight_roi, bg_box_med):
    bx1, by1, bx2, by2 = box_in_ctx
    bw, bh = max(1, bx2 - bx1), max(1, by2 - by1)
    if bg_box_med < 60:
        thr_w, min_roi = 115.0, 3
    elif bg_box_med < 120:
        thr_w, min_roi = 162.0, 5
    else:
        thr_w, min_roi = 192.0, 5

    light_bin = (gp > thr_w).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(light_bin, 8)
    if n <= 1:
        return np.zeros_like(gp, np.uint8), thr_w
    roi_counts = np.bincount(lab[tight_roi > 0].ravel(), minlength=n)
    in_counts = np.bincount(lab[by1:by2, bx1:bx2].ravel(), minlength=n)

    cores = np.zeros_like(gp, np.uint8)
    st_l = st.tolist()
    dark_ref = 95.0 if bg_box_med < 60 else 130.0
    for k in range(1, n):
        roi_n = int(roi_counts[k])
        if roi_n < min_roi:
            continue
        kx, ky, kw, kh, ka = [int(v) for v in st_l[k]]
        in_n = int(in_counts[k])
        out_n = ka - in_n
        if max(kw, kh) > max(165.0, 2.2 * min(bw, bh)) and out_n > 0.55 * max(1, in_n):
            continue
        if ka > max(3200, 1.1 * bw * bh) and out_n > 0.8 * max(1, in_n):
            continue
        # local slice ring dark fraction
        pad = 8
        sx1, sy1 = max(0, kx - pad), max(0, ky - pad)
        sx2, sy2 = min(gp.shape[1], kx + kw + pad), min(gp.shape[0], ky + kh + pad)
        sub = (lab[sy1:sy2, sx1:sx2] == k)
        ring = (cv2.dilate(sub.astype(np.uint8), _ell(15)) > 0) & (~sub)
        if int(ring.sum()) == 0:
            continue
        if float((gp[sy1:sy2, sx1:sx2][ring] < dark_ref).mean()) >= 0.16:
            cores[sy1:sy2, sx1:sx2][sub] = 1
    return cores, thr_w


def extract_glyph_mask(gray, box, mode_hint="auto", force_polarity=None, bubble_box=None):
    H, W = gray.shape
    x1, y1, x2, y2 = [int(round(v)) for v in box]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(W, x2), min(H, y2)
    if x2 <= x1 or y2 <= y1:
        return np.zeros((H, W), np.uint8), dict(mode="empty", is_white_bubble=False, mask_px=0)

    bw, bh = x2 - x1, y2 - y1
    pad = max(12, min(20, int(min(bw, bh) * 0.14)))
    ctx = max(70, pad + 52)
    cx1, cy1 = max(0, x1 - ctx), max(0, y1 - ctx)
    cx2, cy2 = min(W, x2 + ctx), min(H, y2 + ctx)
    gp = gray[cy1:cy2, cx1:cx2]
    box_in_ctx = (x1 - cx1, y1 - cy1, x2 - cx1, y2 - cy1)
    x1c, y1c, x2c, y2c = box_in_ctx

    tight_roi = np.zeros_like(gp, np.uint8)
    gy1 = max(0, (y1 - pad) - cy1)
    gy2 = min(gp.shape[0], (y2 + pad) - cy1)
    gx1 = max(0, (x1 - pad) - cx1)
    gx2 = min(gp.shape[1], (x2 + pad) - cx1)
    if gx2 > gx1 and gy2 > gy1:
        tight_roi[gy1:gy2, gx1:gx2] = 1
    else:
        tight_roi[y1c:y2c, x1c:x2c] = 1

    is_white_paper = _is_white_paper_box(gp, *box_in_ctx)
    bg_box_med = float(np.median(gp[y1c:y2c, x1c:x2c]))

    if force_polarity == "white" or mode_hint == "white_text":
        pol = "white"
    elif force_polarity == "dark" or mode_hint == "black_text":
        pol = "dark"
    else:
        pol = None

    # Dark branch: clean whole-component glyph cores (bubble wall protected at page level by restore-on-top)
    wall_d1 = None
    d_keep = _dark_core_components(gp, box_in_ctx, tight_roi, wall_dil=None)
    # Fill small enclosed holes (hollow tube interiors) on kept whole components
    d_holes = _fill_enclosed_islands(d_keep, max_hole_area=3800)
    # Restrict to components whose centers are reasonably near tight_roi so distant frame tails don't enter
    n_d, l_d, st_d, cent_d = cv2.connectedComponentsWithStats(d_holes, 8)
    ys, xs = np.where(tight_roi > 0)
    trx1, try1, trx2, try2 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
    ids_d = []
    out_pad = int(pad * 0.7)
    for k in range(1, n_d):
        kx, ky, kw, kh, ka = [int(v) for v in st_d[k]]
        cx_k, cy_k = cent_d[k]
        if (trx1 - out_pad <= cx_k <= trx2 + out_pad and try1 - out_pad <= cy_k <= try2 + out_pad
                and kx + kw >= trx1 - out_pad and kx <= trx2 + out_pad and ky + kh >= try1 - out_pad and ky <= try2 + out_pad):
            ids_d.append(k)
    dark_kept = np.isin(l_d, ids_d).astype(np.uint8) if ids_d else np.zeros_like(gp, np.uint8)

    # White-bubble tight mask: cores + 3px dilate + grey anti-aliasing fringe (<210) within 4px (uncut components)
    base_t = cv2.dilate(dark_kept, _ell(7))  # radius 3
    edge_t = ((gp < 210) & (cv2.dilate(base_t, _ell(7)) > 0)).astype(np.uint8)
    m_dark_tight = ((base_t > 0) | (edge_t > 0)).astype(np.uint8)

    # Non-white halo mask: per dark component local bg decides halo inclusion
    near_d2 = cv2.dilate(dark_kept, _ell(5)) > 0
    dark_edge = ((gp < 188) & near_d2).astype(np.uint8)
    u_dark = ((dark_kept > 0) | (dark_edge > 0)).astype(np.uint8)
    n_h, l_h, _, _ = cv2.connectedComponentsWithStats(dark_kept, 8)
    halo_u8 = np.zeros_like(gp, np.uint8)
    st_h = cv2.connectedComponentsWithStats(dark_kept, 8)[2]
    for k in range(1, n_h):
        kx, ky, kw, kh, ka = [int(v) for v in st_h[k]]
        if ka < 6:
            continue
        sx1, sy1 = max(0, kx - 18), max(0, ky - 18)
        sx2, sy2 = min(gp.shape[1], kx + kw + 18), min(gp.shape[0], ky + kh + 18)
        sub = (l_h[sy1:sy2, sx1:sx2] == k)
        if int(sub.sum()) == 0:
            continue
        ring_k = (cv2.dilate(sub.astype(np.uint8), _ell(33)) > 0) & (cv2.dilate(sub.astype(np.uint8), _ell(9)) == 0)
        if int(ring_k.sum()) < 20:
            continue
        gsub = gp[sy1:sy2, sx1:sx2]
        bg_k = float(np.median(gsub[ring_k]))
        if bg_k >= 226.0:
            continue
        near_k = cv2.dilate(sub.astype(np.uint8), _ell(13)) > 0
        hk = (gsub > max(195.0, bg_k + 16.0)) & near_k
        halo_u8[sy1:sy2, sx1:sx2][hk] = 1

    m_dark_wide = cv2.dilate(((u_dark > 0) | (halo_u8 > 0)).astype(np.uint8), _ell(5)).astype(np.uint8)

    # White branch
    w_cores, thr_w = _white_core_components(gp, box_in_ctx, tight_roi, bg_box_med)
    if bg_box_med < 35:
        # Pure black background: every bright pixel inside tight_roi is text (incl. dakuten & dots)
        m_white = cv2.dilate(((gp > 62) & (tight_roi > 0)).astype(np.uint8), _ell(5)).astype(np.uint8)
    elif bg_box_med < 105:
        # Dark hair / black background with white text: tight white core + 1px edge only, no black outline bloat
        near_w1 = cv2.dilate(w_cores, _ell(3)) > 0
        w_cores_full = ((w_cores > 0) | ((gp > max(80.0, thr_w - 30.0)) & near_w1)).astype(np.uint8) & tight_roi
        m_white = cv2.dilate(w_cores_full, _ell(3)).astype(np.uint8)
    else:
        w_fringe_thr = max(100.0, thr_w - 28.0) if bg_box_med < 60 else max(150.0, thr_w - 22.0)
        near_w2 = cv2.dilate(w_cores, _ell(3)) > 0
        w_cores_full = ((w_cores > 0) | ((gp > w_fringe_thr) & near_w2)).astype(np.uint8) & tight_roi
        near_w4 = cv2.dilate(w_cores_full, _ell(9)) > 0  # 4px radius for mid-tone clothes outline
        dark_outline = ((gp < 135) & near_w4).astype(np.uint8)
        m_white = cv2.dilate(((w_cores_full > 0) | (dark_outline > 0)).astype(np.uint8), _ell(3)).astype(np.uint8)

    punct_extra = np.zeros_like(gp, np.uint8)
    chosen = "auto"
    is_wb_out = False
    if pol == "white":
        m = m_white
        chosen = "glyph_white_core_ring"
    elif pol == "dark":
        if (is_white_paper or bg_box_med >= 235) and mode_hint != "lama_wide":
            # Pure light bubble interior (median>=235): tight glyph mask + interior punctuation/dots
            # + nearby quote bracket corners, all merged AFTER center-pruning so nothing is lost.
            ix1, iy1 = x1c + 2, y1c + 2
            ix2, iy2 = x2c - 2, y2c - 2
            m_dots = np.zeros_like(gp, np.uint8)
            if ix2 > ix1 and iy2 > iy1:
                inner_roi = np.zeros_like(gp, np.uint8)
                inner_roi[iy1:iy2, ix1:ix2] = 1
                d_sub = ((gp < 175) & (inner_roi > 0)).astype(np.uint8)
                nd, ld, sd, _ = cv2.connectedComponentsWithStats(d_sub, 8)
                for kd in range(1, nd):
                    dkx, dky, dkw, dkh, dka = [int(v) for v in sd[kd]]
                    if 3 <= dka <= 110 and max(dkw, dkh) <= 14:
                        if dkx > ix1 and dky > iy1 and (dkx + dkw) < ix2 and (dky + dkh) < iy2:
                            m_dots[ld == kd] = 1
                m_dots = cv2.dilate(m_dots, _ell(5)).astype(np.uint8)
            near_t = cv2.dilate((m_dark_tight > 0).astype(np.uint8), _ell(15)) > 0  # 7px radius
            sub_ink = np.zeros_like(gp, np.uint8)
            if ix2 > ix1 and iy2 > iy1:
                sub_ink[iy1:iy2, ix1:ix2] = (gp[iy1:iy2, ix1:ix2] < 185).astype(np.uint8)
            nq, lq, sq, _ = cv2.connectedComponentsWithStats(sub_ink, 8)
            m_q = np.zeros_like(gp, np.uint8)
            for kq in range(1, nq):
                qx, qy, qw, qh, qa = [int(v) for v in sq[kq]]
                if qa < 3 or qa > 500 or max(qw, qh) > 42:
                    continue
                if qx <= ix1 or qy <= iy1 or (qx + qw) >= ix2 or (qy + qh) >= iy2:
                    continue
                # Whole-component decision: keep if component has >=3px within 7px of glyph cores
                ov_t = int(((lq == kq) & near_t).sum())
                if ov_t >= 3:
                    m_q[lq == kq] = 1
            m_q = cv2.dilate(m_q, _ell(5)).astype(np.uint8)
            punct_extra = ((m_dots > 0) | (m_q > 0)).astype(np.uint8)
            m = m_dark_tight
            chosen = "bubble_dark_tight"
            is_wb_out = True
        else:
            m = m_dark_wide
            chosen = "glyph_dark_core_halo"
    else:
        d_cnt = int(dark_kept[y1c:y2c, x1c:x2c].sum())
        w_cnt = int(w_cores[y1c:y2c, x1c:x2c].sum())
        if is_white_paper:
            add_w = (w_cnt > 60 and w_cnt > 0.35 * max(1, d_cnt) and bg_box_med < 215)
            m = m_dark_tight | (m_white if add_w else 0)
            chosen = "bubble_dark_tight"
            is_wb_out = not add_w
        else:
            mixed = (d_cnt > 40 and w_cnt > 40 and min(d_cnt, w_cnt) >= 0.12 * max(d_cnt, w_cnt))
            if mixed:
                m = m_dark_wide | m_white
                chosen = "mixed_glyph_local"
            elif (w_cnt > d_cnt * 0.65 and w_cnt > 25) or (bg_box_med < 85 and w_cnt > 25) or mode_hint == "white_text":
                m = m_white
                chosen = "white_on_art_glyph"
            else:
                m = m_dark_wide
                chosen = "dark_halo_glyph"

    m_u8 = (m > 0).astype(np.uint8)
    # Whole-component pruning by center inside OCR box (+ tiny margin), never slicing components
    pad_c = max(4, min(8, int(min(bw, bh) * 0.05)))
    ex1, ey1, ex2, ey2 = x1c - pad_c, y1c - pad_c, x2c + pad_c, y2c + pad_c
    nn, ll, ss, cc = cv2.connectedComponentsWithStats(m_u8, 8)
    keep_ids = []
    for kk in range(1, nn):
        cx_k, cy_k = cc[kk]
        if ex1 <= cx_k <= ex2 and ey1 <= cy_k <= ey2:
            keep_ids.append(kk)
    m_u8 = np.isin(ll, keep_ids).astype(np.uint8) if keep_ids else np.zeros_like(m_u8)
    if punct_extra.any():
        m_u8 = ((m_u8 > 0) | (punct_extra > 0)).astype(np.uint8)

    if mode_hint == "lama_wide" and pol != "white":
        # True wide mask for lama_wide: also include dark strokes fused with background line art
        # that dark_kept pruned (e.g. glyphs crossing clothing folds), so no partial kana remains.
        inner = np.zeros_like(gp, np.uint8)
        ix1, iy1 = max(0, x1c - 3), max(0, y1c - 3)
        ix2, iy2 = min(gp.shape[1], x2c + 3), min(gp.shape[0], y2c + 3)
        if ix2 > ix1 and iy2 > iy1:
            inner[iy1:iy2, ix1:ix2] = 1
        extra_dark = ((gp < 155) & (inner > 0)).astype(np.uint8)
        extra_dark = cv2.dilate(extra_dark, _ell(7)).astype(np.uint8)
        m_u8 = ((m_u8 > 0) | (extra_dark > 0)).astype(np.uint8)
        is_wb_out = False

    full = np.zeros((H, W), np.uint8)
    full[cy1:cy2, cx1:cx2] = m_u8 * 255
    return full, dict(mode=chosen, polarity=pol, is_white_bubble=bool(is_wb_out),
                      bg_med=round(bg_box_med, 1), mask_px=int(m_u8.sum()))


def _protected_bubble_interior(gray, bubble_box, anchor_xy, v_box):
    """Exact bubble interior incl. interior glyph islands (no closing through bubble wall)."""
    H, W = gray.shape
    bx1, by1 = max(0, int(round(bubble_box[0]))), max(0, int(round(bubble_box[1])))
    bx2, by2 = min(W, int(round(bubble_box[2]))), min(H, int(round(bubble_box[3])))
    if bx2 - bx1 < 14 or by2 - by1 < 14:
        return None
    patch = gray[by1:by2, bx1:bx2]
    pass_b = (patch > 165).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(pass_b, 4)
    if n <= 1:
        return None
    border = set(int(v) for v in np.unique(np.concatenate([lab[0, :], lab[-1, :], lab[:, 0], lab[:, -1]]))) - {0}

    # Vote labels inside v_box (avoid border labels = outside paper)
    vx1 = min(max(int(v_box[0]) - bx1, 0), bx2 - bx1)
    vx2 = min(max(int(v_box[2]) - bx1, 0), bx2 - bx1)
    vy1 = min(max(int(v_box[1]) - by1, 0), by2 - by1)
    vy2 = min(max(int(v_box[3]) - by1, 0), by2 - by1)
    lbl = 0
    if vx2 > vx1 and vy2 > vy1:
        cnts = np.bincount(lab[vy1:vy2, vx1:vx2].ravel(), minlength=n)
        for k in range(1, n):
            if k not in border and cnts[k] > (cnts[lbl] if lbl != 0 else 0):
                lbl = k
    if lbl == 0:
        ax = min(max(int(round(anchor_xy[0])) - bx1, 0), bx2 - bx1 - 1)
        ay = min(max(int(round(anchor_xy[1])) - by1, 0), by2 - by1 - 1)
        lbl = int(lab[ay, ax])
        if lbl in border:
            lbl = 0
    if lbl == 0:
        return None

    comp = (lab == lbl).astype(np.uint8)
    # Fill enclosed glyph islands inside interior (islands not connected to patch border)
    full_in = _fill_enclosed_islands(comp, max_hole_area=int(0.25 * (bx2 - bx1) * (by2 - by1)))
    # Erode 1px to stay strictly off inner wall pixels
    inner = cv2.erode(full_in, np.ones((3, 3), np.uint8))
    if int(inner.sum()) < 40:
        inner = full_in
    out = np.zeros((H, W), np.uint8)
    out[by1:by2, bx1:bx2] = inner
    return out


def _filter_comps_outside_prot(m_u8, prot_mask, drop_frac=0.25):
    """Keep whole erase components that don't substantially belong to protected ts=False regions.

    Never pixel-cuts a component: either keep it 100% intact or drop it 100% (no Telea grey smudge).
    """
    m = (m_u8 > 0).astype(np.uint8)
    if not m.any() or not (prot_mask > 0).any():
        return m
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
    if n <= 1:
        return m
    areas = st[:, 4].astype(np.float64)
    overlaps = np.bincount(lab[prot_mask > 0].ravel(), minlength=n)
    ids = [k for k in range(1, n) if areas[k] >= 4 and overlaps[k] < drop_frac * max(1.0, areas[k])]
    return np.isin(lab, ids).astype(np.uint8) if ids else np.zeros_like(m)


def compute_wall_components(gray, bubble_rects, erase_ref_mask=None):
    """Pure bubble-wall dark connected components along REAL bubble_box perimeters.

    Never exempts components that substantially overlap active erase glyph masks (so touching
    wall-adjacent glyphs are still erased). Whole components, never neighbor text cores.
    """
    H, W = gray.shape
    wall_mask = np.zeros((H, W), np.uint8)
    seen = set()
    erase_b = (erase_ref_mask > 0) if erase_ref_mask is not None else None
    for rect in bubble_rects:
        if not rect or len(rect) != 4:
            continue
        key = tuple(int(round(v)) for v in rect)
        if key in seen:
            continue
        seen.add(key)
        bx1, by1, bx2, by2 = key
        bw_b, bh_b = bx2 - bx1, by2 - by1
        if bw_b < 20 or bh_b < 20:
            continue
        d_in = max(6, min(12, int(min(bw_b, bh_b) * 0.10)))
        d_out = 4
        cx1, cy1 = max(0, bx1 - d_out - 10), max(0, by1 - d_out - 10)
        cx2, cy2 = min(W, bx2 + d_out + 10), min(H, by2 + d_out + 10)
        if cx2 <= cx1 or cy2 <= cy1:
            continue
        sub_g = gray[cy1:cy2, cx1:cx2]
        band = np.zeros(sub_g.shape, np.uint8)
        band[max(0, (by1 - cy1) - d_in):min(cy2 - cy1, (by2 - cy1) + d_in),
             max(0, (bx1 - cx1) - d_in):min(cx2 - cx1, (bx2 - cx1) + d_in)] = 1
        ix1, iy1 = max(0, bx1 - cx1 + d_in), max(0, by1 - cy1 + d_in)
        ix2, iy2 = min(cx2 - cx1, bx2 - cx1 - d_in), min(cy2 - cy1, by2 - cy1 - d_in)
        if ix2 > ix1 and iy2 > iy1:
            band[iy1:iy2, ix1:ix2] = 0
        dark = (sub_g < 165).astype(np.uint8)
        n, lab, st, _ = cv2.connectedComponentsWithStats(dark, 8)
        if n <= 1:
            continue
        in_band = np.bincount(lab[band > 0].ravel(), minlength=n)
        areas = st[:, 4].astype(np.float64)
        ids = []
        for k in range(1, n):
            ka = areas[k]
            if ka < 20 or max(st[k][2], st[k][3]) < 24:
                continue
            if (in_band[k] / max(1.0, ka)) < 0.55:
                continue
            if erase_b is not None:
                comp_sel = (lab == k)
                ov_e = int((comp_sel & erase_b[cy1:cy2, cx1:cx2]).sum())
                if ov_e >= 0.12 * ka:
                    continue  # overlaps active text mask too much -> not a pure wall line
            ids.append(k)
        if ids:
            sel = np.isin(lab, ids).astype(np.uint8)
            wall_mask[cy1:cy2, cx1:cx2] |= sel
    return wall_mask


def _eff_char_count(s):
    """Count non-punctuation, non-ellipsis-dot, non-prolonged-sound characters (keep ? ! and kanji/kana)."""
    s = re.sub(r'[\s．.…・。、，,ー\-—~～:：;；（）()「」『』“”"\'\[\]【】]', '', str(s or ''))
    return len(s)


def _rect_area(r):
    return max(1.0, float(max(0, r[2] - r[0])) * max(0, r[3] - r[1]))


def _filter_small_pb_components(m_raw, it, pb_all):
    """Drop whole erase components that lie mostly (>=55%) inside an independent small ts=False pb box."""
    m = (m_raw > 0).astype(np.uint8)
    if not m.any() or not pb_all or it.get('white_text'):
        return m_raw, 0
    bx = it['box']
    area_b = _rect_area(bx)
    small_rects = []
    for pb in pb_all:
        pbx = pb['box']
        if _rect_area(pbx) <= 1.35 * area_b:
            small_rects.append(pbx)
    if not small_rects:
        return m_raw, 0

    n, lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
    drop_ids = []
    for k in range(1, n):
        kx, ky, kw, kh, ka = [int(v) for v in st[k]]
        if ka < 4:
            continue
        sel = (lab == k)
        cnt_in = 0
        for r in small_rects:
            rx1, ry1, rx2, ry2 = [int(round(v)) for v in r]
            ix1, iy1 = max(kx, rx1), max(ky, ry1)
            ix2, iy2 = min(kx + kw, rx2), min(ky + kh, ry2)
            if ix2 <= ix1 or iy2 <= iy1:
                continue
            sub_sel = sel[iy1:iy2, ix1:ix2]
            cnt_in += int(sub_sel.sum())
        if cnt_in >= 0.55 * ka:
            drop_ids.append(k)
    if drop_ids:
        out = np.where(np.isin(lab, drop_ids), 0, m * 255).astype(np.uint8)
        return out, len(drop_ids)
    return (m * 255).astype(np.uint8), 0


def _thin_wall_ring_protect(gray, kept_bubble_pbs):
    """Protect bubble-wall arcs of TRUE elliptical ts=False bubbles only.

    Guards against non-elliptical SFX/irregular shapes (like 20_u04 whose bubble_box ellipse cuts
    into a neighbouring bubble's glyph):
      - text tight box / bubble_box area ratio in [0.12, 0.58];
      - ring dark-pixel groups (5x5 bridged) count <= 7 (continuous ellipse arcs, not many fragments).
    Inside accepted ellipses, only long arc groups (raw ink>=85 and angular span>=9 deg) are exempted
    at original gray<178 pixels, so stray touching glyph tips (small isolated groups) are still erased.
    """
    H, W = gray.shape
    out = np.zeros((H, W), np.uint8)
    seen = set()
    ell3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    for pb in (kept_bubble_pbs or []):
        b = pb.get('box')
        r = pb.get('bubble_box')
        if not b or not r or len(r) != 4 or len(b) != 4:
            continue
        if _rect_area(b) / _rect_area(r) < 0.12 or _rect_area(b) / _rect_area(r) > 0.58:
            continue
        key = tuple(int(round(v)) for v in r)
        if key in seen:
            continue
        seen.add(key)
        x1, y1, x2, y2 = [float(v) for v in r]
        bw, bh = x2 - x1, y2 - y1
        if bw < 20 or bh < 20:
            continue
        cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
        rx, ry = bw / 2.0, bh / 2.0
        pad = 16
        sx1, sy1 = max(0, int(x1) - pad), max(0, int(y1) - pad)
        sx2, sy2 = min(W, int(x2) + pad), min(H, int(y2) + pad)
        sub_g = gray[sy1:sy2, sx1:sx2]
        yy, xx = np.mgrid[sy1:sy2, sx1:sx2].astype(np.float64)
        r2 = ((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2
        ring_g = (r2 >= 0.83) & (r2 <= 1.17)
        dark_in = (ring_g & (sub_g < 178)).astype(np.uint8)
        grp = cv2.dilate(dark_in, ell3)
        n, lab = cv2.connectedComponents(grp, 8)
        # Count non-trivial groups to verify ellipse-ness
        non_triv = 0
        for k in range(1, n):
            sel = (lab == k) & (dark_in > 0)
            if int(sel.sum()) >= 5:
                non_triv += 1
        if non_triv > 7 or non_triv == 0:
            continue
        for k in range(1, n):
            sel = (lab == k) & (dark_in > 0)
            cnt = int(sel.sum())
            if cnt < 5:
                continue
            ys, xs = np.where(sel)
            ang = np.degrees(np.arctan2((ys + sy1 - cy) / ry, (xs + sx1 - cx) / rx)) % 360.0
            ang_sorted = np.sort(ang)
            gaps = np.diff(np.concatenate([ang_sorted, [ang_sorted[0] + 360.0]]))
            span = 360.0 - float(gaps.max())
            if cnt >= 85 and span >= 9.0:
                sub_out = out[sy1:sy2, sx1:sx2]
                sub_out[sel] = 255
    return out


def _trim_trailing_kept_blocks(gray, m_raw, it, overlap_pb_rects):
    """Remove trailing main-glyph components belonging to overlapping ts=False kept units."""
    H, W = gray.shape
    m_u = (m_raw > 0).astype(np.uint8)
    m_out = m_u * 255
    extra = np.zeros((H, W), np.uint8)
    if it.get('white_text') or not overlap_pb_rects or not m_u.any():
        return m_out, extra, 0
    n_jp = _eff_char_count(it.get('jp'))
    n_ocr = _eff_char_count(it.get('ocr_text'))
    cands = [n for n in (n_jp, n_ocr) if n >= 2]
    if not cands:
        return m_out, extra, 0
    n_exp = min(cands)

    n, lab, st, cent = cv2.connectedComponentsWithStats(m_u, 8)
    blocks = []
    for k in range(1, n):
        kx, ky, kw, kh, ka = [int(v) for v in st[k]]
        if ka < 200 or min(kw, kh) < 16:
            continue
        blocks.append(dict(id=k, cx=float(cent[k][0]), cy=float(cent[k][1]), w=kw, h=kh, ka=ka))
    if len(blocks) <= n_exp:
        return m_out, extra, 0

    x1, y1, x2, y2 = [int(round(v)) for v in it['box']]
    bw_b, bh_b = max(1, x2 - x1), max(1, y2 - y1)
    horizontal = bool(it.get('horizontal')) or (bw_b >= bh_b * 1.25)
    ordered = []
    if not horizontal:
        avg_w = max(10.0, float(np.mean([b['w'] for b in blocks])))
        col_tol = max(16.0, avg_w * 0.70)
        cols = []
        for b in sorted(blocks, key=lambda z: -z['cx']):
            placed = False
            for col in cols:
                if abs(b['cx'] - col[0]) <= col_tol:
                    col[1].append(b)
                    col[0] = float(np.mean([q['cx'] for q in col[1]]))
                    placed = True
                    break
            if not placed:
                cols.append([b['cx'], [b]])
        cols.sort(key=lambda c: -c[0])
        for col in cols:
            ordered.extend(sorted(col[1], key=lambda z: z['cy']))
    else:
        avg_h = max(10.0, float(np.mean([b['h'] for b in blocks])))
        row_tol = max(14.0, avg_h * 0.60)
        rows = []
        for b in sorted(blocks, key=lambda z: z['cy']):
            placed = False
            for row in rows:
                if abs(b['cy'] - row[0]) <= row_tol:
                    row[1].append(b)
                    row[0] = float(np.mean([q['cy'] for q in row[1]]))
                    placed = True
                    break
            if not placed:
                rows.append([b['cy'], [b]])
        rows.sort(key=lambda r: r[0])
        for row in rows:
            ordered.extend(sorted(row[1], key=lambda z: z['cx']))

    removed = 0
    for b in ordered[n_exp:]:
        gx, gy = b['cx'], b['cy']
        in_pb = any((p[0] - 2) <= gx <= (p[2] + 2) and (p[1] - 2) <= gy <= (p[3] + 2) for p in overlap_pb_rects)
        if not in_pb:
            continue
        zone = (lab == b['id'])
        m_out[zone] = 0
        near_z = cv2.dilate(zone.astype(np.uint8), _ell(5)) > 0
        prot_px = near_z & (gray < 190)
        extra[prot_px] = 255
        removed += 1
    return m_out, extra, removed


def build_protected_mask(gray, items, protected_boxes, active_mask=None, active_item_masks=None):
    """Pure ts=False glyph-stroke protection mask (255 on protected pixels, disjoint from walls handled separately).

    - ts=False bubble: glyph mask pixels inside inscribed ellipse (0.40x), restricted to actual dark/bright
      stroke pixels (gray<178 or >140) so bubble white interior is NOT protected as a block;
    - ts=False free: original stroke components (dark gp<135 / bright gp>140) with centroid outside all
      active OCR rectangles (+2px), plus 1px fringe of those strokes.
    """
    H, W = gray.shape
    prot = np.zeros((H, W), np.uint8)
    active_rects = [(int(it["box"][0]) - 2, int(it["box"][1]) - 2, int(it["box"][2]) + 2, int(it["box"][3]) + 2) for it in items]

    for pb in (protected_boxes or []):
        b = pb["box"]
        x1, y1, x2, y2 = [int(round(v)) for v in b]
        wt = bool(pb.get("white_text"))
        kind = pb.get("kind", "free")

        if kind == "bubble":
            bb = pb.get("bubble_box") or b
            bx1, by1, bx2, by2 = [int(round(v)) for v in bb]
            bw_b, bh_b = max(1, bx2 - bx1), max(1, by2 - by1)
            cx_b, cy_b = (bx1 + bx2) / 2.0, (by1 + by2) / 2.0
            ax_b, ay_b = max(4.0, bw_b * 0.40), max(4.0, bh_b * 0.40)
            mp_full, _ = extract_glyph_mask(gray, b, mode_hint=pb.get("mode_hint", "auto"),
                                            force_polarity=("white" if wt else "dark"), bubble_box=None)
            mp = (mp_full > 0).astype(np.uint8)
            in_b = np.zeros((H, W), np.uint8)
            bx1c, by1c, bx2c, by2c = max(0, x1), max(0, y1), min(W, x2), min(H, y2)
            if bx2c > bx1c and by2c > by1c:
                in_b[by1c:by2c, bx1c:bx2c] = 1
            mp = mp & in_b
            lx1, ly1 = max(0, int(cx_b - ax_b) - 2), max(0, int(cy_b - ay_b) - 2)
            lx2, ly2 = min(W, int(cx_b + ax_b) + 3), min(H, int(cy_b + ay_b) + 3)
            sub_y, sub_x = np.mgrid[ly1:ly2, lx1:lx2]
            ez = (((sub_x - cx_b) / ax_b) ** 2 + ((sub_y - cy_b) / ay_b) ** 2) <= 1.0
            gs = gray[ly1:ly2, lx1:lx2]
            ink = (gs > 140) if wt else (gs < 178)
            prot[ly1:ly2, lx1:lx2] |= ((mp[ly1:ly2, lx1:lx2] > 0) & ez & ink).astype(np.uint8)
            continue

        # ts=False free: protect original stroke pixels inside pb box that lie OUTSIDE all active
        # erase rectangles (+1px), so overlapping cross-panel catch-all boxes never block erasing
        # of active text nor fail to protect their own glyphs outside active boxes.
        lx1, ly1, lx2, ly2 = max(0, x1), max(0, y1), min(W, x2), min(H, y2)
        if lx2 > lx1 and ly2 > ly1:
            in_act = np.zeros((ly2 - ly1, lx2 - lx1), np.uint8)
            for ax1, ay1, ax2, ay2 in active_rects:
                ax1b, ay1b = max(lx1, ax1 + 1), max(ly1, ay1 + 1)
                ax2b, ay2b = min(lx2, ax2 - 1), min(ly2, ay2 - 1)
                if ax2b > ax1b and ay2b > ay1b:
                    in_act[ay1b - ly1:ay2b - ly1, ax1b - lx1:ax2b - lx1] = 1
            gs = gray[ly1:ly2, lx1:lx2]
            own_zone = (in_act == 0)
            core_s = (gs < 145) & own_zone if not wt else (gs > 145) & own_zone
            near_s = cv2.dilate(core_s.astype(np.uint8), _ell(3)) > 0
            fringe_s = ((gs < 185) if not wt else (gs > 115)) & near_s & own_zone
            tmp = np.zeros((ly2 - ly1, lx2 - lx1), np.uint8)
            tmp[core_s | fringe_s] = 1
            prot[ly1:ly2, lx1:lx2] |= tmp

    build_protected_mask.last_core = (prot > 0).astype(np.uint8) * 255
    return (prot > 0).astype(np.uint8) * 255


build_protected_mask.last_core = None


def continuity_fill_clean(img_bgr, mask_u8, forbidden_u8=None, max_shift=180):
    """Fill mask using best background-continuity candidate (100% new pixels inside mask)."""
    H, W = img_bgr.shape[:2]
    m = (mask_u8 > 0)
    if int(m.sum()) == 0:
        return img_bgr.copy(), dict(mode="empty")

    ys, xs = np.where(m)
    bw_m = max(1, int(xs.max() - xs.min() + 1))
    bh_m = max(1, int(ys.max() - ys.min() + 1))
    mx_shift = int(min(max_shift, max(bw_m, bh_m) * 1.6 + 60))
    pad = mx_shift + 50
    x0, y0 = max(0, int(xs.min()) - pad), max(0, int(ys.min()) - pad)
    x1, y1 = min(W, int(xs.max()) + pad + 1), min(H, int(ys.max()) + pad + 1)
    sub = img_bgr[y0:y1, x0:x1]
    ms = m[y0:y1, x0:x1]
    sh, sw = ms.shape

    if forbidden_u8 is not None:
        f_local = (forbidden_u8[y0:y1, x0:x1] > 0) & (~ms)
        forb = cv2.dilate(f_local.astype(np.uint8), _ell(17)) > 0
    else:
        forb = np.zeros_like(ms, dtype=bool)

    ring_out = (cv2.dilate(ms.astype(np.uint8), _ell(27)) > 0) & (cv2.dilate(ms.astype(np.uint8), _ell(9)) == 0) & (~forb) & (~ms)
    ry, rx = np.where(ring_out)
    if len(ry) < 20:
        ring_out = (cv2.dilate(ms.astype(np.uint8), _ell(13)) > 0) & (~ms) & (~forb)
        ry, rx = np.where(ring_out)
    if len(ry) == 0:
        med = np.median(sub[ms], axis=0).astype(np.uint8)
        res = img_bgr.copy()
        tmp = res[y0:y1, x0:x1].copy()
        tmp[ms] = med
        res[y0:y1, x0:x1] = tmp
        return res, dict(mode="median_only")

    if len(ry) > 1100:
        ii = np.linspace(0, len(ry) - 1, 1100).astype(int)
        ry, rx = ry[ii], rx[ii]
    dst_ring_all = sub[ry, rx].astype(np.float32)

    my, mx = np.where(ms)
    if len(my) > 600:
        mi = np.linspace(0, len(my) - 1, 600).astype(int)
        my_s, mx_s = my[mi], mx[mi]
    else:
        my_s, mx_s = my, mx

    src_clean_base = (~ms) & (~forb)

    shifts = set()
    for dx in range(-56, 57, 4):
        for dy in range(-56, 57, 4):
            if dx * dx + dy * dy >= 18 * 18:
                shifts.add((dx, dy))
    dx_min = max(30, int(bw_m * 0.85))
    dx_max = min(mx_shift, int(bw_m * 1.7) + 50)
    for dx_abs in range(dx_min, max(dx_min + 1, dx_max), 4):
        for dy in range(-48, 49, 12):
            shifts.add((dx_abs, dy))
            shifts.add((-dx_abs, dy))
    dy_min = max(30, int(bh_m * 0.85))
    dy_max = min(mx_shift, int(bh_m * 1.5) + 50)
    for dy_abs in range(dy_min, max(dy_min + 1, dy_max), 5):
        for dx in range(-40, 41, 10):
            shifts.add((dx, dy_abs))
            shifts.add((dx, -dy_abs))
    r_ring = int(min(mx_shift, math.hypot(bw_m, bh_m) * 0.62 + 25))
    if r_ring > 25:
        for rad in sorted(set([max(26, int(r_ring * 0.7)), r_ring])):
            for ang in range(0, 360, 15):
                shifts.add((int(round(rad * math.cos(math.radians(ang)))), int(round(rad * math.sin(math.radians(ang))))))

    shift_list = sorted(shifts, key=lambda t: (abs(t[0]) + abs(t[1]), t[0], t[1]))
    if len(shift_list) > 1500:
        idxs = np.linspace(0, len(shift_list) - 1, 1500).astype(int)
        shift_list = [shift_list[i] for i in sorted(set(idxs))]

    best = None
    best_score = 1e18
    best_err_mean = None

    for dx, dy in shift_list:
        ry_s, rx_s = ry + dy, rx + dx
        my_s2, mx_s2 = my_s + dy, mx_s + dx
        if (ry_s.min() < 0 or ry_s.max() >= sh or rx_s.min() < 0 or rx_s.max() >= sw or
                my_s2.min() < 0 or my_s2.max() >= sh or mx_s2.min() < 0 or mx_s2.max() >= sw):
            continue
        if float(src_clean_base[my_s2, mx_s2].mean()) < 0.985:
            continue
        clean_ring = src_clean_base[ry_s, rx_s]
        clean_frac = float(clean_ring.mean())
        if clean_frac < 0.62:
            continue
        cr = clean_ring
        src_ring = sub[ry_s[cr], rx_s[cr]].astype(np.float32)
        dst_r = dst_ring_all[cr]
        delta = np.median(dst_r - src_ring, axis=0)
        delta = np.clip(delta, -26.0, 26.0)
        diff = np.abs(src_ring + delta[None, :] - dst_r).mean(axis=1)
        err_mean = float(diff.mean())
        err_p85 = float(np.percentile(diff, 85))
        score = 0.62 * err_mean + 0.38 * err_p85 + (1.0 - clean_frac) * 55.0 + 0.012 * math.hypot(dx, dy)
        if score < best_score:
            best_score = score
            best = (dx, dy, delta)
            best_err_mean = err_mean

    xm, ym = rx.mean(), ry.mean()
    xn = (rx.astype(np.float32) - xm) / max(1.0, float(sw))
    yn = (ry.astype(np.float32) - ym) / max(1.0, float(sh))
    A = np.stack([xn, yn, np.ones_like(xn)], axis=1)
    coef, _, _, _ = np.linalg.lstsq(A, dst_ring_all, rcond=None)
    pred_ring = coef[0][None, :] * xn[:, None] + coef[1][None, :] * yn[:, None] + coef[2][None, :]
    plane_err = float(np.abs(pred_ring - dst_ring_all).mean())
    plane_score = plane_err * (1.24 if plane_err > 12.0 else 1.08) + (2.5 if plane_err > 12.0 else 1.2)

    chosen_kind = "offset" if (best is not None and best_score <= plane_score) else "plane"
    out = sub.astype(np.float32).copy()

    if chosen_kind == "offset" and best is not None:
        dx, dy, delta = best
        ys0, ys1 = max(0, -dy), min(sh, sh - dy)
        xs0, xs1 = max(0, -dx), min(sw, sw - dx)
        cand_px = out.copy()
        cand_px[ys0:ys1, xs0:xs1] = out[ys0 + dy:ys1 + dy, xs0 + dx:xs1 + dx]
        cand_px = np.clip(cand_px + delta[None, None, :], 0, 255)
        out[ms] = cand_px[ms]
        info = dict(mode="offset", dx=int(dx), dy=int(dy), boundary_err=round(best_err_mean, 2),
                    plane_err=round(plane_err, 2), best_score=round(best_score, 2), plane_score=round(plane_score, 2))
    else:
        m_xn = (mx.astype(np.float32) - xm) / max(1.0, float(sw))
        m_yn = (my.astype(np.float32) - ym) / max(1.0, float(sh))
        plane_in = coef[0][None, :] * m_xn[:, None] + coef[1][None, :] * m_yn[:, None] + coef[2][None, :]
        out[my, mx] = np.clip(plane_in, 0, 255)
        info = dict(mode="plane", plane_err=round(plane_err, 2),
                    best_offset_err=(round(best_err_mean, 2) if best_err_mean is not None else None),
                    best_score=(round(best_score, 2) if best is not None else None), plane_score=round(plane_score, 2))

    res = img_bgr.copy()
    tmp = res[y0:y1, x0:x1].copy()
    tmp[ms] = np.clip(out[ms], 0, 255).astype(np.uint8)
    res[y0:y1, x0:x1] = tmp
    return res, info


def lama_boundary_color_match(lama_out_bgr, orig_bgr, mask, clamp=20.0):
    """Correct overall brightness offset of LaMa hole interior ONLY when outer ring is uniform."""
    m = (mask > 0).astype(np.uint8)
    if int(m.sum()) == 0:
        return lama_out_bgr
    out = lama_out_bgr.copy().astype(np.float32)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
    for k in range(1, n):
        mk = (lab == k).astype(np.uint8)
        if int(st[k][4]) < 40:
            continue
        kx, ky, kw, kh = [int(v) for v in st[k, :4]]
        sx1, sy1 = max(0, kx - 16), max(0, ky - 16)
        sx2, sy2 = min(m.shape[1], kx + kw + 16), min(m.shape[0], ky + kh + 16)
        sub_m = (lab[sy1:sy2, sx1:sx2] == k).astype(np.uint8)
        inner = ((cv2.dilate(sub_m, _ell(19)) > 0) & (sub_m > 0)) & (cv2.erode(sub_m, _ell(5)) == 0)
        outer = (cv2.dilate(sub_m, _ell(27)) > 0) & (sub_m == 0) & (cv2.dilate(sub_m, _ell(7)) == 0)
        if int(inner.sum()) < 10 or int(outer.sum()) < 10:
            continue
        o_g = orig_bgr[sy1:sy2, sx1:sx2][outer].astype(np.float32)
        if float(o_g.std()) > 30.0:
            continue  # non-uniform ring (hair + paper boundary etc.): trust LaMa local synthesis
        lama_in_mean = out[sy1:sy2, sx1:sx2][inner].mean(axis=0)
        orig_out_mean = o_g.mean(axis=0)
        delta = np.clip(orig_out_mean - lama_in_mean, -clamp, clamp)
        target = out[sy1:sy2, sx1:sx2][sub_m.astype(bool)] + delta[None, :]
        out[sy1:sy2, sx1:sx2][sub_m.astype(bool)] = np.clip(target, 0, 255)
    return np.clip(out, 0, 255).astype(np.uint8)


def _merge_clusters(masks, link_dist=14):
    boxes = []
    for i, m in enumerate(masks):
        ys, xs = np.where(m > 0)
        if len(xs) == 0:
            continue
        boxes.append((i, int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1))
    parent = list(range(len(masks)))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for a in range(len(boxes)):
        i, ax1, ay1, ax2, ay2 = boxes[a]
        for b in range(a + 1, len(boxes)):
            j, bx1, by1, bx2, by2 = boxes[b]
            if (max(ax1, bx1) - link_dist < min(ax2, bx2) and
                    max(ay1, by1) - link_dist < min(ay2, by2)):
                union(i, j)
    groups = {}
    for i in range(len(masks)):
        groups.setdefault(find(i), []).append(i)
    return list(groups.values())


def clean_page_smart(lama, img_bgr, gray, items, protected_boxes=None):
    """Page-level smart cleaner. Returns (clean_bgr, total_mask_u8, stats)."""
    H, W = gray.shape
    modes = {}

    # 1. Raw per-item erase masks (no whole-component dropping by wall/proximity!)
    raw_items = []
    raw_active_union = np.zeros((H, W), np.uint8)
    for idx, it in enumerate(items):
        iid = str(it.get("id", idx))
        wt = bool(it.get("white_text"))
        kind = it.get("kind", "free")
        hint = it.get("mode_hint", "auto")
        if wt:
            fp = "white"
        elif kind == "bubble" and hint not in ("white_text", "lama_wide"):
            fp = "dark"
        else:
            fp = None
        m0, info = extract_glyph_mask(gray, it["box"], mode_hint=hint, force_polarity=fp, bubble_box=None)
        m0 = (m0 > 0).astype(np.uint8) * 255
        raw_items.append((iid, it, hint, wt, m0, info))
        raw_active_union |= (m0 > 0).astype(np.uint8)

    # 2. Bubble-wall arcs only for true elliptical ts=False bubbles
    kept_bubble_pbs = [pb for pb in (protected_boxes or []) if pb.get("kind") == "bubble" and not pb.get("white_text")]
    wall_thin = _thin_wall_ring_protect(gray, kept_bubble_pbs)

    # 3. Remove components belonging to small independent ts=False boxes, then trim trailing kept
    #    leading glyphs caught in cross-panel catch-all boxes, then build stroke protection mask.
    extra_prot = np.zeros((H, W), np.uint8)
    trimmed_raw_items = []
    pb_all = protected_boxes or []
    for iid, it, hint, wt, m_raw, info in raw_items:
        m_raw, n_small_drop = _filter_small_pb_components(m_raw, it, pb_all)
        if n_small_drop:
            info["small_pb_dropped_comps"] = int(n_small_drop)
        bx = it["box"]
        ov_pbs = []
        for pb in pb_all:
            pbx = pb["box"]
            ov = max(0, min(bx[2], pbx[2]) - max(bx[0], pbx[0])) * max(0, min(bx[3], pbx[3]) - max(bx[1], pbx[1]))
            if ov > 0:
                ov_pbs.append(pbx)
        if ov_pbs and (m_raw > 0).any():
            m_trim, extra_t, n_rm = _trim_trailing_kept_blocks(gray, m_raw, it, ov_pbs)
            m_raw = m_trim
            if n_rm:
                extra_prot |= extra_t
                info["trimmed_kept_blocks"] = int(n_rm)
        trimmed_raw_items.append((iid, it, hint, wt, m_raw, info))
    raw_items = trimmed_raw_items

    if protected_boxes:
        protected_mask = build_protected_mask(gray, items, protected_boxes, active_mask=raw_active_union)
        protected_mask |= extra_prot
        prot_core = protected_mask
    else:
        protected_mask = extra_prot
        prot_core = protected_mask

    telea_mask = np.zeros((H, W), np.uint8)
    nonwhite_items = []
    for iid, it, hint, wt, m_raw, info in raw_items:
        m = (m_raw > 0).astype(np.uint8) * 255
        m = m & (255 - prot_core) & (255 - wall_thin)
        info["mask_px_after_prot"] = int((m > 0).sum())

        if hint == "telea_full":
            info["route"] = "telea_full"
            telea_mask |= m
        elif info.get("is_white_bubble") and not wt and hint != "lama_wide":
            info["route"] = "telea_tight"
            telea_mask |= m
        else:
            info["route"] = "continuity_or_lama"
            nonwhite_items.append((iid, m * 255))
        modes[iid] = info

    masks_only = [m for (_, m) in nonwhite_items]
    for k in range(len(masks_only)):
        masks_only[k] = (masks_only[k] & (1 - (telea_mask > 0).astype(np.uint8))).astype(np.uint8) * 255

    out = img_bgr.copy()
    if int((telea_mask > 0).sum()) > 0:
        t_res = cv2.inpaint(img_bgr, telea_mask, 4, cv2.INPAINT_TELEA)
        out[telea_mask > 0] = t_res[telea_mask > 0]
        # Conservative Telea speck cleanup: tiny dark specks inside telea holes surrounded by white paper
        t_gray = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)
        speck_bin = ((telea_mask > 0) & (t_gray < 165)).astype(np.uint8)
        ns, ls, ss, _ = cv2.connectedComponentsWithStats(speck_bin, 8)
        for k in range(1, ns):
            kx, ky, kw, kh, ka = [int(v) for v in ss[k]]
            if ka > 18:
                continue
            rx1, ry1 = max(0, kx - 6), max(0, ky - 6)
            rx2, ry2 = min(W, kx + kw + 6), min(H, ky + kh + 6)
            ring_r = (cv2.dilate((ls[ry1:ry2, rx1:rx2] == k).astype(np.uint8), _ell(13)) > 0) & (telea_mask[ry1:ry2, rx1:rx2] == 0)
            if int(ring_r.sum()) < 10:
                continue
            orig_sub = gray[ry1:ry2, rx1:rx2]
            med_bg = float(np.median(orig_sub[ring_r]))
            if med_bg >= 225.0:
                sel_s = (ls[ry1:ry2, rx1:rx2] == k)
                out_patch = out[ry1:ry2, rx1:rx2]
                out_patch[sel_s] = (int(round(med_bg)),) * 3

    total_nonwhite_mask = np.zeros((H, W), np.uint8)
    off_modes_cnt = 0
    plane_modes_cnt = 0
    lama_needed_mask = np.zeros((H, W), np.uint8)
    cont_stats = []

    valid_pairs = [(nonwhite_items[k][0], masks_only[k]) for k in range(len(masks_only)) if int((masks_only[k] > 0).sum()) > 0]
    clusters = _merge_clusters([m for (_, m) in valid_pairs], link_dist=4)
    other_all = np.zeros((H, W), np.uint8)
    for (_, m) in valid_pairs:
        other_all |= m

    for grp in clusters:
        cl_mask = np.zeros((H, W), np.uint8)
        for idx_in_valid in grp:
            cl_mask |= valid_pairs[idx_in_valid][1]
        total_nonwhite_mask |= cl_mask
        other_cl = (other_all > 0) & (cl_mask == 0)
        forb = np.zeros((H, W), np.uint8)
        forb[(protected_mask > 0) | other_cl] = 255

        c_res, c_info = continuity_fill_clean(img_bgr, cl_mask, forbidden_u8=forb)
        c_info["cluster_px"] = int((cl_mask > 0).sum())
        cont_stats.append(c_info)

        use_it = False
        if c_info["mode"] == "offset" and c_info.get("boundary_err", 999) <= 16.0:
            use_it = True
            off_modes_cnt += 1
        elif c_info["mode"] == "plane" and c_info.get("plane_err", 999) <= 4.0:
            use_it = True
            plane_modes_cnt += 1

        if use_it:
            out[cl_mask > 0] = c_res[cl_mask > 0]
        else:
            lama_needed_mask[cl_mask > 0] = 255

    lama_crops = 0
    if int((lama_needed_mask > 0).sum()) > 0:
        lama_raw, lama_crops = lama.inpaint(out, lama_needed_mask)
        lama_corr = lama_boundary_color_match(lama_raw, out, lama_needed_mask)
        out[lama_needed_mask > 0] = lama_corr[lama_needed_mask > 0]

    # Pure preservation: protected glyph-stroke pixels & pure wall components were never masked (or are
    # excluded here strictly); everything outside total_mask is untouched original image.
    total_mask = ((telea_mask > 0) | (total_nonwhite_mask > 0)).astype(np.uint8) * 255
    total_mask[prot_core > 0] = 0
    total_mask[wall_thin > 0] = 0
    final = np.where((total_mask > 0)[..., None], out, img_bgr)

    changed_outside = int((np.any(final != img_bgr, axis=2) & (total_mask == 0)).sum())
    stats = dict(
        modes=modes, lama_crops=int(lama_crops), telea_px=int((telea_mask > 0).sum()),
        mask_pixels=int((total_mask > 0).sum()), changed_outside_mask=changed_outside,
        protected_px=int((protected_mask > 0).sum()),
        continuity_offset=off_modes_cnt, continuity_plane=plane_modes_cnt,
        lama_fallback_px=int((lama_needed_mask > 0).sum()),
        continuity_info=cont_stats[:40],
    )
    return final.astype(np.uint8), total_mask, stats
