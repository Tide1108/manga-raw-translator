# -*- coding: utf-8 -*-
"""Configurable chapter typesetter reusing verified v8 vertical text layout rules."""
import os, sys, json, re
sys.dont_write_bytecode = True
import bootstrap  # noqa: F401
import numpy as np
import cv2
import jieba
from PIL import Image

from typeset_core import (
    make_block, auto_layout, ellipse_mask_for_region, VMAP,
)
import v8_tokenize


def load_protected(profile, trans=None):
    terms = list(dict.fromkeys(profile.get('protected_terms', [])))
    for k, v in profile.get('glossary', {}).items():
        if v and len(v) >= 2:
            terms.append(v)
    # Dynamically protect quoted phrases 『…』 / “…” (inner len 2..10) so quotes never split phrases
    if trans:
        import re
        for us in trans.values():
            for u in us:
                zh = u.get('zh', '')
                for m in re.findall(r'『([^』]{2,10})』|“([^”]{2,10})”', zh):
                    w = m[0] or m[1]
                    if w:
                        terms.append(w)
    terms = sorted(set(terms), key=len, reverse=True)
    for w in terms:
        jieba.add_word(w, freq=10000000)
    import typeset_core as _tc
    _tc.PROTECTED_UNITS = set(terms)
    return terms


def find_img(d, name):
    for ext in ('.png', '.jpg', '.webp'):
        p = os.path.join(d, name + ext)
        if os.path.exists(p):
            return p
    raise FileNotFoundError(os.path.join(d, name))


def run_layout(src_dir, trans_json, run_dir, profile_json, overrides_json=None):
    profile = bootstrap.load_profile(profile_json)
    body_font = profile['body_font']
    title_font = profile['title_font']
    if not os.path.isabs(body_font):
        body_font = os.path.join(bootstrap.ROOT, body_font)
    if not os.path.isabs(title_font):
        title_font = os.path.join(bootstrap.ROOT, title_font)

    trans = json.load(open(trans_json, encoding='utf-8'))
    protected = load_protected(profile, trans)
    overrides = json.load(open(overrides_json, encoding='utf-8')) if overrides_json and os.path.exists(overrides_json) else {}
    trans_dir = os.path.join(run_dir, 'translated')
    os.makedirs(trans_dir, exist_ok=True)

    all_metrics = []
    failures = []
    logs = []

    for pg in sorted(trans.keys()):
        clean_path = os.path.join(run_dir, 'clean', pg + '.png')
        if not os.path.exists(clean_path):
            clean_path = find_img(src_dir, pg)
        clean_bgr = cv2.imdecode(np.fromfile(clean_path, dtype=np.uint8), cv2.IMREAD_COLOR)
        H, W = clean_bgr.shape[:2]
        clean_rgb = cv2.cvtColor(clean_bgr, cv2.COLOR_BGR2RGB)
        gray_clean = cv2.cvtColor(clean_bgr, cv2.COLOR_BGR2GRAY)
        # Distance from any remaining dark line (bubble outline, panel border, dense black art)
        dark_lines = (gray_clean < 130).astype(np.uint8)
        dist_from_dark = cv2.distanceTransform(1 - dark_lines, cv2.DIST_L2, 5)
        layer = Image.new('RGBA', (W, H), (0, 0, 0, 0))

        units = [u for u in trans[pg] if u.get('ts') and str(u.get('zh', '')).strip()]
        for u in units:
            if not u.get('horizontal', False):
                u['zh'] = re.sub(r'…{2,}', '……', re.sub(r'\s+', '', u['zh']))
        # First compute region/safe/target for each unit
        prepared = []
        for u in units:
            uid = u['uid']
            x1, y1, x2, y2 = u['box']
            anchor = ((x1 + x2) / 2.0, (y1 + y2) / 2.0)
            horizontal = u.get('horizontal', False)
            white_text = u.get('white_text', False)
            stroke_white = bool(u.get('stroke_white', False))
            is_title = bool(u.get('is_title', False))
            bx_a, by_a = max(0, int(x1)), max(0, int(y1))
            bx_b, by_b = min(W, int(x2)), min(H, int(y2))
            # Objective background brightness from cleaned page (used for color/stroke guards)
            bg_g = float(np.median(gray_clean[by_a:by_b, bx_a:bx_b])) if (bx_b > bx_a and by_b > by_a) else 255.0
            bright_frac = float(np.mean(gray_clean[by_a:by_b, bx_a:bx_b] > 235)) if (bx_b > bx_a and by_b > by_a) else 1.0
            # Non-bubble text whose cleaned backdrop is pure white paper: black text without halo is always crisp
            # (prevents hollow white-core or thin outlined glyphs misclassified as halo_white / float_black).
            if u.get('kind') != 'bubble' and not is_title and bg_g >= 225 and bright_frac >= 0.85:
                white_text = False
                stroke_white = False
            elif horizontal and white_text and bg_g >= 230:
                white_text = False
                stroke_white = False
            color = (255, 255, 255, 255) if white_text else (0, 0, 0, 255)
            stroke_rgb = [255, 255, 255, 255] if stroke_white else [0, 0, 0, 255]
            fontpath = title_font if is_title else body_font
            variation = profile.get('title_variation') if is_title else (
                'Medium' if (stroke_white or white_text or u.get('kind') != 'bubble') else None)

            if horizontal:
                if is_title:
                    reg = [max(0, x1 - 14), max(0, y1 - 6), min(W, x2 + 14), min(H, y2 + 6)]
                    target = u.get('h_target', 54)
                else:
                    reg = [max(0, x1 - 12), max(0, y1 - 14), min(W, x2 + 24), min(H, y2 + 14)]
                    target = u.get('h_target', 38)
                safe = np.zeros((H, W), bool)
                safe[reg[1] + 2:max(reg[1] + 3, reg[3] - 2), reg[0] + 2:max(reg[0] + 3, reg[2] - 2)] = True
            elif u.get('kind') == 'bubble' and u.get('bubble_box') and not white_text:
                bx1, by1 = max(0, int(round(u['bubble_box'][0]))), max(0, int(round(u['bubble_box'][1])))
                bx2, by2 = min(W, int(round(u['bubble_box'][2]))), min(H, int(round(u['bubble_box'][3])))
                inset = max(4, min(16, int(min(max(1, bx2 - bx1), max(1, by2 - by1)) * 0.06)))
                safe = np.zeros((H, W), bool)
                reg = None
                if bx2 - bx1 >= 24 and by2 - by1 >= 24:
                    # Real bubble interior from cleaned page bright region -> distance from curved walls,
                    # so text never sits on rounded bubble outlines or spills across clipped borders.
                    patch = gray_clean[by1:by2, bx1:bx2]
                    bright = (patch > 195).astype(np.uint8)
                    bright = cv2.morphologyEx(bright, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
                    ncc, labc = cv2.connectedComponents(bright, connectivity=8)
                    ax = int(min(max(anchor[0], bx1), bx2 - 1)) - bx1
                    ay = int(min(max(anchor[1], by1), by2 - 1)) - by1
                    lbl = int(labc[ay, ax]) if ncc > 1 else 0
                    if lbl == 0 and ncc > 1:
                        sx1, sy1 = max(0, int(x1) - bx1), max(0, int(y1) - by1)
                        sx2, sy2 = min(bx2 - bx1, int(x2) - bx1), min(by2 - by1, int(y2) - by1)
                        sub = labc[sy1:sy2, sx1:sx2]
                        counts = np.bincount(sub.ravel(), minlength=ncc)[1:] if sub.size else []
                        lbl = int(np.argmax(counts)) + 1 if len(counts) and max(counts) > 0 else 1
                    comp = (labc == lbl).astype(np.uint8) if lbl > 0 else bright
                    min_dim_b = min(bx2 - bx1, by2 - by1)
                    if min_dim_b < 60:
                        # Tiny bubbles: bright pixels alone cannot cross dark bubble outline -> use dist mask directly
                        comp = cv2.morphologyEx(comp, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
                        dist = cv2.distanceTransform(comp, cv2.DIST_L2, 5)
                        safe[by1:by2, bx1:bx2] = (dist >= 2.5) & (dist_from_dark[by1:by2, bx1:bx2] >= 2)
                    else:
                        comp = cv2.morphologyEx(comp, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
                        dist = cv2.distanceTransform(comp, cv2.DIST_L2, 5)
                        # Loose bubble_box ellipse as outer bound only; true curved-wall clearance comes
                        # from dist >= inset on the cleaned bright interior and dist_from_dark.
                        ecx, ecy = (bx1 + bx2) / 2.0, (by1 + by2) / 2.0
                        erx = max(4.0, (bx2 - bx1) / 2.0 - max(2, inset // 3))
                        ery = max(4.0, (by2 - by1) / 2.0 - max(2, inset // 3))
                        yy, xx = np.mgrid[0:(by2 - by1), 0:(bx2 - bx1)]
                        ell = (((xx + bx1 - ecx) / erx) ** 2 + ((yy + by1 - ecy) / ery) ** 2) <= 1.0
                        line_clear = 5
                        safe[by1:by2, bx1:bx2] = (dist >= inset) & ell & (dist_from_dark[by1:by2, bx1:bx2] >= line_clear)
                    # Reserve sibling units' original text footprints inside the same bubble area
                    for ou in units:
                        if ou['uid'] == uid:
                            continue
                        ox1, oy1, ox2, oy2 = ou['box']
                        if ox2 < bx1 - 10 or ox1 > bx2 + 10 or oy2 < by1 - 10 or oy1 > by2 + 10:
                            continue
                        sy1b, sy2b = max(by1, int(oy1) - 8), min(by2, int(oy2) + 8)
                        sx1b, sx2b = max(bx1, int(ox1) - 8), min(bx2, int(ox2) + 8)
                        if sy2b > sy1b and sx2b > sx1b:
                            safe[sy1b:sy2b, sx1b:sx2b] = False
                    ys, xs = np.where(safe)
                    if len(ys) > 50:
                        reg = [int(max(bx1, xs.min() - 4)), int(max(by1, ys.min() - 4)),
                               int(min(bx2, xs.max() + 5)), int(min(by2, ys.max() + 5))]
                if reg is None:
                    reg = [bx1, by1, bx2, by2]
                    safe[by1:by2, bx1:bx2] = True
                target = u['target']
            else:
                reg = [max(0, x1 - 6), max(0, y1 - 8), min(W, x2 + 12), min(H, y2 + 12)]
                safe = np.zeros((H, W), bool)
                safe[reg[1] + 1:max(reg[1] + 2, reg[3] - 1), reg[0] + 1:max(reg[0] + 2, reg[2] - 1)] = True
                target = u['target']
            if u.get('layout_box') and len(u['layout_box']) == 4:
                lx1, ly1, lx2, ly2 = [int(round(v)) for v in u['layout_box']]
                reg = [max(0, lx1), max(0, ly1), min(W, lx2), min(H, ly2)]
                if reg[2] - reg[0] >= 16 and reg[3] - reg[1] >= 16:
                    safe = np.zeros((H, W), bool)
                    safe[reg[1] + 1:reg[3] - 1, reg[0] + 1:reg[2] - 1] = True
                    anchor = ((reg[0] + reg[2]) / 2.0, (reg[1] + reg[3]) / 2.0)
            prepared.append(dict(u=u, reg=reg, safe=safe, target=target, color=color, white_text=white_text,
                                 stroke_white=stroke_white, stroke_rgb=stroke_rgb, bg_g=bg_g,
                                 fontpath=fontpath, variation=variation, horizontal=horizontal, anchor=anchor))

        def stroke_for(p, size):
            if p['white_text']:
                # On dark cleaned background, pure white needs no inward-eating black outline;
                # on light/mid backgrounds use a bold outline that keeps a bright white core.
                return 0 if p.get('bg_g', 255) < 80 else max(2, int(round(size / 13)))
            if p['stroke_white']:
                return max(2, int(round(size / 16)))
            return 0

        # Run initial layout for all units
        placed = {}
        for idx, p in enumerate(prepared):
            u = p['u']
            uid = u['uid']
            ov = overrides.get(uid)
            ov_cols = ov[1] if ov and len(ov) > 1 and ov[1] is not None else None
            fixed = ov[0] if ov_cols is not None else None  # fixed size only when explicit columns given
            eff_target = ov[0] if ov and ov[0] is not None else p['target']
            sw = stroke_for(p, eff_target)
            p['target'] = eff_target
            res = auto_layout(u['zh'], eff_target, p['reg'], p['safe'], p['fontpath'], p['color'], sw,
                              p['horizontal'], p['variation'], p['anchor'], fixed_size=fixed,
                              segment_fn=v8_tokenize.segment_units, overrides_cols=ov_cols,
                              stroke_color=p['stroke_rgb'])
            if res is None:
                failures.append([uid, 'no_fit'])
                logs.append(f'FAIL {uid}: no fit in {p["reg"]} target={p["target"]}')
            else:
                size, cols, block, A, pos = res
                placed[uid] = dict(idx=idx, size=size, cols=cols, pos=pos, manual_ov=ov is not None)

        # Sibling font-size unification (units sharing same bubble_box must share final font size)
        sib_groups = {}
        for p in prepared:
            u = p['u']
            key = u.get('group_id', u['uid'])
            sib_groups.setdefault(key, []).append(u['uid'])
        for key, uids in sib_groups.items():
            have = [uid for uid in uids if uid in placed]
            if len(have) < 2:
                continue
            min_sz = min(placed[uid]['size'] for uid in have)
            for uid in have:
                if placed[uid]['size'] == min_sz and placed[uid]['size'] == min(placed[x]['size'] for x in have):
                    pass
            for uid in have:
                if placed[uid]['size'] != min_sz and not placed[uid]['manual_ov']:
                    p = next(x for x in prepared if x['u']['uid'] == uid)
                    sw = stroke_for(p, min_sz)
                    res = auto_layout(p['u']['zh'], min_sz, p['reg'], p['safe'], p['fontpath'], p['color'], sw,
                                      p['horizontal'], p['variation'], p['anchor'], fixed_size=min_sz,
                                      segment_fn=v8_tokenize.segment_units, stroke_color=p['stroke_rgb'])
                    if res is not None:
                        size, cols, block, A, pos = res
                        placed[uid] = dict(idx=placed[uid]['idx'], size=size, cols=cols, pos=pos,
                                           manual_ov=placed[uid]['manual_ov'])
                        logs.append(f'SIBLING unify {key} {uid} -> {min_sz}px')
                    else:
                        logs.append(f'SIBLING unify failed {uid} at {min_sz}px')

        # Sequential placement with occupancy of already-placed Chinese glyphs so separate
        # units (e.g. multi-lobe merged bubbles, adjacent float captions) never overlap or interleave.
        occupied = np.zeros((H, W), np.uint8)
        kern = np.ones((11, 11), np.uint8)
        for p in prepared:
            uid = p['u']['uid']
            if uid not in placed:
                continue
            info = placed[uid]
            u = p['u']
            sz0 = info['size']
            sw = stroke_for(p, sz0)
            ov = overrides.get(uid)
            ov_cols = ov[1] if ov and len(ov) > 1 and ov[1] is not None else None
            occ_dil = cv2.dilate(occupied, kern) > 0
            safe_eff = p['safe'] & ~occ_dil

            def try_place(fixed_sz, safe_mask, use_ov=True):
                s = stroke_for(p, fixed_sz if fixed_sz else sz0)
                return auto_layout(u['zh'], fixed_sz or p['target'], p['reg'], safe_mask, p['fontpath'],
                                   p['color'], s, p['horizontal'], p['variation'], p['anchor'],
                                   fixed_size=fixed_sz,
                                   segment_fn=v8_tokenize.segment_units,
                                   overrides_cols=(ov_cols if use_ov else None),
                                   stroke_color=p['stroke_rgb'])

            res = try_place(sz0, safe_eff, use_ov=True)
            if res is None and ov is None:
                # Allow size/column adjustment to stay clear of already placed text
                res = try_place(None, safe_eff, use_ov=False)
            if res is None:
                # Last resort: ignore occupancy rather than dropping text
                res = try_place(sz0, p['safe'], use_ov=True)
            if res is not None:
                size, cols, block, A, pos = res
                info.update(size=size, cols=cols, pos=pos)
                sw = stroke_for(p, size)
            info['sw'] = sw
            block, A = make_block(info['cols'], info['size'], p['fontpath'], p['color'], sw,
                                  p['horizontal'], p['variation'], stroke_color=p['stroke_rgb'])
            px, py = info['pos']
            ah, aw = A.shape
            y_end, x_end = min(H, py + ah), min(W, px + aw)
            if y_end > py and x_end > px:
                occupied[py:y_end, px:x_end] |= A[:y_end - py, :x_end - px].astype(np.uint8)
            px, py = info['pos']
            top = Image.new('RGBA', (W, H), (0, 0, 0, 0))
            top.paste(block, (px, py))
            layer = Image.alpha_composite(layer, top)

            m = dict(
                uid=uid, ids=u['ocr_ids'], group=uid, split_from=u['ocr_ids'],
                size=int(info['size']), target=int(p['target']), cols=len(info['cols']),
                columns=info['cols'], region=p['reg'], is_title=p['u'].get('is_title', False),
                font=os.path.basename(p['fontpath']), font_path=p['fontpath'],
                color='white' if p['white_text'] else 'black', white_text=p['white_text'],
                stroke_width=int(sw), stroke_color=p['stroke_rgb'], horizontal=bool(p['horizontal']),
                group_id=u.get('group_id', uid),
                variation=p['variation'], mode='horizontal' if p['horizontal'] else 'vertical',
                pos=[int(px), int(py)], alpha_hw=[int(A.shape[0]), int(A.shape[1])],
            )
            all_metrics.append([pg, m])

        comp = Image.alpha_composite(Image.fromarray(clean_rgb).convert('RGBA'), layer).convert('RGB')
        comp.save(os.path.join(trans_dir, pg + '.png'))
        print(f'P{pg}: placed {sum(1 for m in all_metrics if m[0]==pg)}/{len(units)}', flush=True)

    json.dump(dict(metrics=all_metrics, failures=failures, title_font=title_font, body_font=body_font),
              open(os.path.join(run_dir, 'layout_metrics.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    open(os.path.join(run_dir, 'layout_log.txt'), 'w', encoding='utf-8').write('\n'.join(logs))
    print('TOTAL BLOCKS', len(all_metrics), 'FAILURES', failures, flush=True)

    # contact sheet for quick visual review (4 columns)
    pages = sorted(trans.keys())
    thumbs = []
    for pg in pages:
        im = Image.open(os.path.join(trans_dir, pg + '.png')).convert('RGB')
        w0, h0 = im.size
        th = 520
        tw = int(w0 * th / h0)
        thumbs.append(im.resize((tw, th), Image.LANCZOS))
    if thumbs:
        tw = max(t.width for t in thumbs)
        cols_n = 5
        rows_n = (len(thumbs) + cols_n - 1) // cols_n
        sheet = Image.new('RGB', (tw * cols_n, 520 * rows_n), 'white')
        for i, t in enumerate(thumbs):
            sheet.paste(t, ((i % cols_n) * tw, (i // cols_n) * 520))
        sheet.save(os.path.join(run_dir, 'full_contact.jpg'), quality=88)
    return failures
