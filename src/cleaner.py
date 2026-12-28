# -*- coding: utf-8 -*-
"""Manga text cleaner v2: flat-fill pure white bubbles + LaMa for non-uniform backgrounds."""
import os, io
import numpy as np
import cv2
import torch
from torch.jit._serialization import load as jit_load


def _odd(v, lo, hi):
    v = int(max(lo, min(hi, round(v))))
    return v if v % 2 == 1 else v + 1


def build_box_mask(gray, box, mode_hint='auto', pad=10):
    """Returns (mask_full, info, fill_color_or_None).

    fill_color is not None when the surrounding bubble is clean pure white and a direct
    solid fill is cleaner and faster than neural inpainting.
    """
    H, W = gray.shape
    x1, y1, x2, y2 = [int(round(v)) for v in box]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(W, x2), min(H, y2)
    if x2 <= x1 or y2 <= y1:
        return np.zeros((H, W), np.uint8), {'mode': 'empty'}, None
    ex1, ey1 = max(0, x1 - pad), max(0, y1 - pad)
    ex2, ey2 = min(W, x2 + pad), min(H, y2 + pad)
    ctx = 40
    cx1, cy1 = max(0, ex1 - ctx), max(0, ey1 - ctx)
    cx2, cy2 = min(W, ex2 + ctx), min(H, ey2 + ctx)
    gp = gray[cy1:cy2, cx1:cx2]
    bg = cv2.medianBlur(gp, 21)

    tx1, ty1, tx2, ty2 = x1 - cx1, y1 - cy1, x2 - cx1, y2 - cy1
    rx1, ry1, rx2, ry2 = ex1 - cx1, ey1 - cy1, ex2 - cx1, ey2 - cy1
    t_bg = bg[ty1:ty2, tx1:tx2]
    bg_med = float(np.median(t_bg))
    t_gray = gp[ty1:ty2, tx1:tx2]
    wfrac = float((t_gray > 225).mean())
    box_area = float((x2 - x1) * (y2 - y1))

    roi_mask_space = np.zeros_like(gp, np.uint8)
    roi_mask_space[ry1:ry2, rx1:rx2] = 1
    dark_raw = (gp < np.minimum(185, bg - 26)).astype(np.uint8) * roi_mask_space

    def clean_dark_components(dark, touch_thresh=0.8, max_area_ratio=0.30):
        n, lab, st, _ = cv2.connectedComponentsWithStats(dark, 8)
        keep = np.zeros_like(dark)
        prot = np.zeros_like(dark)
        rw, rh = (rx2 - rx1), (ry2 - ry1)
        for k in range(1, n):
            kx, ky, kw, kh, ka = [int(v) for v in st[k]]
            touches = kx <= rx1 or ky <= ry1 or kx + kw >= rx2 or ky + kh >= ry2
            line_like = (kw > 0.82 * rw) or (kh > 0.82 * rh) or (max(kw, kh) > touch_thresh * max(rw, rh) and min(kw, kh) <= 14)
            comp_ys, comp_xs = np.where(lab == k)
            outside_n = int(((comp_xs + cx1 < x1) | (comp_xs + cx1 >= x2) | (comp_ys + cy1 < y1) | (comp_ys + cy1 >= y2)).sum())
            outside_frac = outside_n / max(1, ka)
            inside_tight = (kx >= (x1 - cx1) and ky >= (y1 - cy1) and kx + kw <= (x2 - cx1) and ky + kh <= (y2 - cy1))
            if touches and (outside_frac > 0.35 or (line_like and not inside_tight and outside_frac > 0.18)):
                prot[lab == k] = 1
                continue
            if ka > max_area_ratio * box_area and max(kw, kh) > 1.4 * min(rw, rh):
                continue
            keep[lab == k] = 1
        # dilate protected border lines slightly so halo dilation never eats the bubble outline
        prot = cv2.dilate(prot, np.ones((3, 3), np.uint8), iterations=1)
        return keep, prot

    chosen = 'black_on_white'
    mask_local = np.zeros_like(gp, np.uint8)
    fill_color = None

    # Pure white bubble interior: local median-blur background is white AND 8 outward rays from the
    # tight box stay bright (>228) until the crisp bubble border (rejects radial glow bubbles and gray panels).
    is_white_bg = False
    if bg_med >= 225 and wfrac > 0.40:
        p10s = []
        Hg, Wg = gray.shape
        dirs = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (1, -1), (-1, 1), (1, 1)]
        for dx, dy in dirs:
            vals = []
            for s in range(2, 44):
                if dx == 0:
                    px, py = int((x1 + x2) / 2), int(y2 + s if dy > 0 else y1 - s)
                elif dy == 0:
                    px, py = int(x2 + s if dx > 0 else x1 - s), int((y1 + y2) / 2)
                else:
                    px = int(x2 + s * 0.7) if dx > 0 else int(x1 - s * 0.7)
                    py = int(y2 + s * 0.7) if dy > 0 else int(y1 - s * 0.7)
                if not (0 <= px < Wg and 0 <= py < Hg):
                    break
                v = int(gray[py, px])
                if v < 90:
                    break
                vals.append(v)
            if vals:
                p10s.append(float(np.percentile(vals, 10)))
        ray_p10_med = float(np.median(p10s)) if p10s else 0.0
        is_white_bg = (ray_p10_med >= 228.0)

    # Long-run guard: Telea white-fill ('black_text') only safe on white paper.
    # On colored/watercolor backgrounds reroute to lama_wide (LaMa) to avoid white smears.
    if mode_hint == 'black_text' and bg_med < 220:
        mode_hint = 'lama_wide'

    if mode_hint == 'lama_wide':
        # White text with thick dark outline + outer glow on textured/halftone backgrounds:
        # standard auto mask often misses isolated trailing glyphs (like '。') or white cores whose
        # halo was protected as a border component. Union auto mask with tight-box dark glyph parts
        # and outline-adjacent white cores, close per-glyph gaps, then dilate to cover outer glow.
        m_base_full, info_base, _ = build_box_mask(gray, box, mode_hint='auto', pad=pad)
        m_base_l = (m_base_full[cy1:cy2, cx1:cx2] > 0).astype(np.uint8)

        n, lab, st, _ = cv2.connectedComponentsWithStats(dark_raw, 8)
        extra_dark = np.zeros_like(dark_raw)
        bw, bh = max(1, tx2 - tx1), max(1, ty2 - ty1)
        rw, rh = max(1, rx2 - rx1), max(1, ry2 - ry1)
        for k in range(1, n):
            kx, ky, kw, kh, ka = [int(v) for v in st[k]]
            if ka < 4 or ka > 0.35 * box_area:
                continue
            touches = kx <= rx1 or ky <= ry1 or kx + kw >= rx2 or ky + kh >= ry2
            line_like = (kw > 0.85 * rw or kh > 0.85 * rh or
                         (min(kw, kh) <= 6 and max(kw, kh) > 0.8 * max(rw, rh)))
            inside_tight2 = (kx >= tx1 and ky >= ty1 and kx + kw <= tx2 and ky + kh <= ty2)
            if touches and line_like and not inside_tight2:
                continue
            cxc, cyc = kx + kw / 2.0, ky + kh / 2.0
            if (tx1 - 6 <= cxc <= tx2 + 6) and (ty1 - 6 <= cyc <= ty2 + 6):
                extra_dark[lab == k] = 1

        near_dark = cv2.dilate(((dark_raw > 0) | (m_base_l > 0)).astype(np.uint8), np.ones((19, 19), np.uint8), iterations=1)
        light_c = ((gp > np.maximum(200, bg + 18)) & (roi_mask_space > 0) & (near_dark > 0)).astype(np.uint8)
        nl, labl, stl, _ = cv2.connectedComponentsWithStats(light_c, 8)
        white_keep = np.zeros_like(light_c)
        for k in range(1, nl):
            kx, ky, kw, kh, ka = [int(v) for v in stl[k]]
            if ka < 5 or kw > 0.8 * bw or kh > 0.5 * bh:
                continue
            white_keep[labl == k] = 1

        union_m = ((m_base_l | extra_dark | white_keep) > 0).astype(np.uint8)
        union_m = cv2.morphologyEx(union_m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
        m_wide_l = cv2.dilate(union_m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (27, 27)), iterations=1)
        roi_l = np.zeros_like(m_wide_l)
        roi_l[max(0, ty1 - 16):min(gp.shape[0], ty2 + 16), max(0, tx1 - 16):min(gp.shape[1], tx2 + 16)] = 1
        mask_local_l = (m_wide_l & roi_l).astype(np.uint8)

        full = np.zeros((H, W), np.uint8)
        full[cy1:cy2, cx1:cx2] = mask_local_l * 255
        info_base.update(mode='lama_wide', mask_px=int(mask_local_l.sum()))
        return full, info_base, None

    if mode_hint == 'halo_dark':
        # Black text cores with soft white halo on textured art: simple core threshold, per-glyph dilation
        # without cross-column closing or border-component dropping.
        chosen = 'halo_dark'
        pad_roi = np.zeros_like(gp, np.uint8)
        hx1, hy1 = max(0, rx1 - 4), max(0, ry1 - 4)
        hx2, hy2 = min(gp.shape[1], rx2 + 4), min(gp.shape[0], ry2 + 4)
        pad_roi[hy1:hy2, hx1:hx2] = 1
        core_d = ((gp < 115) & (pad_roi > 0)).astype(np.uint8)
        n, lab, st, _ = cv2.connectedComponentsWithStats(core_d, 8)
        keep = np.zeros_like(core_d)
        for k in range(1, n):
            if st[k][4] >= 5:
                keep[lab == k] = 1
        # include the outer dark drop-shadow ring around the white halo, otherwise LaMa continues it inward
        core_closed = cv2.morphologyEx(keep, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
        near_core = cv2.dilate(core_closed, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21)), iterations=1)
        dark_ring = ((gp < 165) & (near_core > 0)).astype(np.uint8)
        merged_c = (keep | dark_ring).astype(np.uint8)
        mask_local = cv2.dilate(merged_c, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13)), iterations=1)
        mask_local &= pad_roi
        # Protect only lines that extend beyond the tight text ROI (true borders/frames), never
        # self-contained vertical em-dashes (——) sitting inside the text box.
        dark_bin = (gp < 130).astype(np.uint8)
        nl_p, lab_p, st_p, _ = cv2.connectedComponentsWithStats(dark_bin, 8)
        line_prot = np.zeros_like(dark_bin)
        rw_p, rh_p = max(1, rx2 - rx1), max(1, ry2 - ry1)
        for kp in range(1, nl_p):
            kx, ky, kw, kh, ka = [int(v) for v in st_p[kp]]
            outside = (kx < rx1 or ky < ry1 or kx + kw > rx2 or ky + kh > ry2)
            thin_span = ((kw > 0.85 * rw_p and kh <= 0.35 * rh_p) or (kh > 0.85 * rh_p and kw <= 0.35 * rw_p))
            if outside and (thin_span or kw > 0.9 * rw_p or kh > 0.9 * rh_p):
                line_prot[lab_p == kp] = 1
        line_prot = cv2.dilate(line_prot, np.ones((5, 5), np.uint8), iterations=1)
        mask_local &= (1 - line_prot)

    elif (mode_hint == 'white_text' and bg_med < 160) or (mode_hint == 'auto' and not is_white_bg and bg_med < 75 and wfrac < 0.35):
        chosen = 'white_on_dark'
        thr = min(228.0, max(95.0, bg_med + 32.0))
        light = ((gp > thr) & (roi_mask_space > 0)).astype(np.uint8)
        n, lab, st, _ = cv2.connectedComponentsWithStats(light, 8)
        keep = np.zeros_like(light)
        for k in range(1, n):
            kx, ky, kw, kh, ka = [int(v) for v in st[k]]
            if ka < 5 or ka > 0.5 * box_area:
                continue
            # drop only extremely thin hair lines (1-2px wide, long)
            if min(kw, kh) <= 2 and ka / max(kw, kh) < 1.5:
                continue
            keep[lab == k] = 1
        # Also catch small bright ellipsis dots just above/below the OCR box (OCR boxes often clip trailing dots)
        ext_y = int(max(26, min(80, (y2 - y1) * 0.22)))
        dot_zone = np.zeros_like(light)
        zx1, zx2 = max(0, tx1 - 6), min(gp.shape[1], tx2 + 6)
        zy1, zy2 = max(0, ty1 - ext_y), min(gp.shape[0], ty2 + ext_y)
        dot_zone[zy1:zy2, zx1:zx2] = 1
        light_all = ((gp > thr) & (dot_zone > 0)).astype(np.uint8)
        nd, labd, std, _ = cv2.connectedComponentsWithStats(light_all, 8)
        for k in range(1, nd):
            kx, ky, kw, kh, ka = [int(v) for v in std[k]]
            if ka >= 4 and kw <= 26 and kh <= 26 and ka / max(kw, kh) >= 0.25:
                keep[labd == k] = 1
        # 19x19 ellipse radius 9px covers the black outline ring + halo fringe + anti-aliasing
        mask_local = cv2.dilate(keep, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19)), iterations=1)
        wide_roi = np.zeros_like(gp, np.uint8)
        wx1, wy1 = max(0, zx1 - 10), max(0, zy1 - 10)
        wx2, wy2 = min(gp.shape[1], zx2 + 10), min(gp.shape[0], zy2 + 10)
        wide_roi[wy1:wy2, wx1:wx2] = 1
        mask_local &= wide_roi

    elif mode_hint == 'black_text' or is_white_bg:
        chosen = 'black_on_white'
        cd, prot = clean_dark_components(dark_raw)
        m = cv2.dilate(cd, np.ones((3, 3), np.uint8), iterations=2)
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        edge_dark = ((gp < 200) & (cv2.dilate(m, np.ones((5, 5), np.uint8)) > 0) & (roi_mask_space > 0)).astype(np.uint8)
        m = (m | edge_dark).astype(np.uint8)
        m = (m & (1 - prot)).astype(np.uint8)
        mask_local = m
        fill_color = 255  # handled by Telea inpaint (never paints outside mask, follows surrounding white)

    else:
        cd, prot = clean_dark_components(dark_raw, touch_thresh=0.72, max_area_ratio=0.25)
        light = ((gp > np.maximum(135, bg + 32)) & (roi_mask_space > 0)).astype(np.uint8)
        light_near = light & (cv2.dilate(cd, np.ones((11, 11), np.uint8)) > 0)
        n_l, n_d = int(light_near.sum()), int(cd.sum())
        r_l = n_l / max(1, n_d)
        if r_l > 0.15 and n_l > 50:
            chosen = 'outlined_text'
            u = (cd | light_near).astype(np.uint8)
            ksz = _odd(min(x2 - x1, y2 - y1) * 0.12, 7, 13)
            closed = cv2.morphologyEx(u, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksz, ksz)))
            bound = cv2.dilate(u, np.ones((5, 5), np.uint8), iterations=2)
            merged = (closed & bound).astype(np.uint8)
            # generous dilation so LaMa never sees leftover glyph outlines to continue
            mask_local = cv2.dilate(merged, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)), iterations=1)
        else:
            chosen = 'black_on_halftone'
            # thin stroke-hugging mask so LaMa does not fill rectangular slabs on glow/gradient backgrounds
            mask_local = cv2.dilate(cd, np.ones((3, 3), np.uint8), iterations=2)

    full = np.zeros((H, W), np.uint8)
    full[cy1:cy2, cx1:cx2] = mask_local * 255
    info = dict(mode=chosen, bg_med=round(bg_med, 1), wfrac=round(wfrac, 3), mask_px=int((mask_local > 0).sum()))
    return full, info, fill_color


class LamaInpainter:
    def __init__(self, model_path, threads=12):
        torch.set_num_threads(threads)
        with open(model_path, 'rb') as f:
            buf = io.BytesIO(f.read())
        self.model = jit_load(buf, map_location='cpu').eval()

    def clean_image(self, img_bgr, gray, items, protected_boxes=None):
        """Smart glyph-mask + background-continuity/LaMa cleaning.

        items: list of dicts with box, mode_hint, white_text, kind, bubble_box, id, uid.
        protected_boxes: ts=False units' boxes whose glyphs/walls must never be touched.
        Guarantees changed_outside_mask == 0 and protected regions unchanged.
        """
        from texture_fill import clean_page_smart
        return clean_page_smart(self, img_bgr, gray, items, protected_boxes=protected_boxes)

    def inpaint(self, img_bgr, mask, margin=96, min_side=384):
        H, W = mask.shape
        out = img_bgr.copy().astype(np.float32)
        dil = cv2.dilate((mask > 0).astype(np.uint8), np.ones((41, 41), np.uint8), iterations=1)
        n, lab, st, _ = cv2.connectedComponentsWithStats(dil, 8)
        crops = []
        for k in range(1, n):
            sub = (lab == k) & (mask > 0)
            ys, xs = np.where(sub)
            if len(xs) == 0:
                continue
            crops.append([int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1])

        changed = True
        while changed:
            changed = False
            merged, used = [], [False] * len(crops)
            for i in range(len(crops)):
                if used[i]:
                    continue
                a = crops[i]
                for j in range(i + 1, len(crops)):
                    if used[j]:
                        continue
                    b = crops[j]
                    m = int(margin * 0.6)
                    if max(a[0], b[0]) - m < min(a[2], b[2]) + m and max(a[1], b[1]) - m < min(a[3], b[3]) + m:
                        nw = [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])]
                        if (nw[2] - nw[0]) <= 1100 and (nw[3] - nw[1]) <= 1100:
                            a = nw
                            used[j] = True
                            changed = True
                used[i] = True
                merged.append(a)
            crops = merged

        for bx1, by1, bx2, by2 in crops:
            x1, y1 = max(0, bx1 - margin), max(0, by1 - margin)
            x2, y2 = min(W, bx2 + margin), min(H, by2 + margin)
            if x2 - x1 < min_side:
                mid = (x1 + x2) // 2
                x1 = max(0, mid - min_side // 2)
                x2 = min(W, x1 + min_side)
                x1 = max(0, x2 - min_side)
            if y2 - y1 < min_side:
                mid = (y1 + y2) // 2
                y1 = max(0, mid - min_side // 2)
                y2 = min(H, y1 + min_side)
                y1 = max(0, y2 - min_side)
            pw, ph = x2 - x1, y2 - y1
            x2 = min(W, x1 + (pw // 8) * 8) if pw % 8 else x2
            y2 = min(H, y1 + (ph // 8) * 8) if ph % 8 else y2
            if x2 - x1 < 64 or y2 - y1 < 64:
                continue

            c_img = img_bgr[y1:y2, x1:x2]
            c_mask = mask[y1:y2, x1:x2]
            if (c_mask > 0).sum() == 0:
                continue
            rgb = cv2.cvtColor(c_img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            t_img = torch.from_numpy(np.transpose(rgb, (2, 0, 1))).unsqueeze(0)
            t_mask = torch.from_numpy((c_mask > 0).astype(np.float32))[None, None]
            with torch.no_grad():
                pred = self.model(t_img, t_mask)[0].permute(1, 2, 0).numpy()
            pred_bgr = cv2.cvtColor(np.clip(pred * 255.0, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR).astype(np.float32)
            alpha = cv2.GaussianBlur((c_mask > 0).astype(np.float32), (3, 3), 0.7)[..., None]
            blended = c_img.astype(np.float32) * (1.0 - alpha) + pred_bgr * alpha
            out[y1:y2, x1:x2] = np.where((c_mask > 0)[..., None], blended, out[y1:y2, x1:x2])

        return np.clip(out, 0, 255).astype(np.uint8), len(crops)
