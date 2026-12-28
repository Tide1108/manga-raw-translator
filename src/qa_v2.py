# -*- coding: utf-8 -*-
"""Real QA gate v2: layout checks + contrast + re-OCR residual detection on cleaned base."""
import os, sys, json, math, re
sys.dont_write_bytecode = True
import bootstrap  # noqa: F401
import numpy as np
import cv2
import jieba
from PIL import Image

from typeset_core import make_block
from layout_v2 import load_protected
import bootstrap as _bs

_DET_CACHE = {}


def get_det_sess():
    import onnxruntime as ort
    sess = _DET_CACHE.get('det')
    if sess is None:
        sess = ort.InferenceSession(_bs.DETECTOR_PATH, providers=['CPUExecutionProvider'])
        _DET_CACHE['det'] = sess
    return sess

RE_JP_CHAR = re.compile(r'[^\u3040-\u30ff\u4e00-\u9fff]')


def find_img(d, name):
    for ext in ('.png', '.jpg', '.webp'):
        p = os.path.join(d, name + ext)
        if os.path.exists(p):
            return p
    raise FileNotFoundError(p)


def run_qa(src_dir, trans_json, run_dir, profile_json, ocr_json, skip_reocr=False):
    profile = bootstrap.load_profile(profile_json)
    protected = load_protected(profile)
    trans = json.load(open(trans_json, encoding='utf-8'))
    ocr = json.load(open(ocr_json, encoding='utf-8'))
    metrics_j = json.load(open(os.path.join(run_dir, 'layout_metrics.json'), encoding='utf-8'))
    blocks = metrics_j['metrics']
    failures = metrics_j.get('failures', [])
    clean_stats_path = os.path.join(run_dir, 'clean_stats.json')
    clean_stats = json.load(open(clean_stats_path, encoding='utf-8')) if os.path.exists(clean_stats_path) else {}

    errors, warnings, report = [], [], []

    def err(msg):
        errors.append(msg); report.append('ERROR  ' + msg)

    def warn(msg):
        warnings.append(msg); report.append('WARN   ' + msg)

    if failures:
        err(f'Layout failures: {failures}')

    # coverage: each ts=True unit appears exactly once with exact text
    block_by_uid = {}
    for pg, m in blocks:
        block_by_uid.setdefault(m['uid'], []).append((pg, m))
    for pg, us in trans.items():
        for u in us:
            if not u.get('ts') or not str(u.get('zh', '')).strip():
                continue
            uid = u['uid']
            if uid not in block_by_uid:
                err(f'{uid}: ts=True unit missing from output blocks')
            elif len(block_by_uid[uid]) != 1:
                err(f'{uid}: duplicated blocks ({len(block_by_uid[uid])})')
    for uid, lst in block_by_uid.items():
        pg, m = lst[0]
        u = next(x for x in trans[pg] if x['uid'] == uid)
        joined = re.sub(r'…{2,}', '……', re.sub(r'\s+', '', ''.join(m['columns'])))
        cmp_zh = re.sub(r'…{2,}', '……', re.sub(r'\s+', '', u['zh']))
        if joined != cmp_zh:
            err(f'{uid}: rendered text {joined!r} != translation {u["zh"]!r}')

        # typography checks
        if not m['horizontal']:
            for term in protected:
                if len(term) < 2 or term not in u['zh']:
                    continue
                if not any(term in c for c in m['columns']):
                    err(f'{uid}: protected term {term!r} split across columns {m["columns"]}')
            if len(u['zh']) >= 6 and m['cols'] > 1:
                one_row = [c for c in m['columns'] if len(c) <= 1]
                if one_row:
                    warn(f'{uid}: single-row column(s) {one_row} in {m["columns"]}')
        elif m['is_title']:
            # A title may be split across multiple horizontal boxes on the cover;
            # accept both numbered (第NN话) and final-chapter (最终话) title forms.
            if ('第' in joined and '话' in joined) and not re.search(r'第\d+(?:\.\d+)?话', joined):
                err(f'{uid}: chapter number broken in title {m["columns"]}')
    # Page-level check: pages with title blocks must contain 第NN话 or 最终话 in at least one of them
    for pg in sorted(trans.keys()):
        tms = [m for lst in block_by_uid.values() for (p, m) in lst if p == pg and m.get('is_title')]
        if tms and not any(re.search(r'(第\d+(?:\.\d+)?话|最终话)', ''.join(m['columns'])) for m in tms):
            err(f'P{pg}: title blocks missing chapter number (第NN话/最终话)')

    # geometry, overlap, contrast
    pages = sorted(trans.keys())
    clean_gray = {}
    orig_gray = {}
    for pg in pages:
        cpath = os.path.join(run_dir, 'clean', pg + '.png')
        if os.path.exists(cpath):
            clean_gray[pg] = cv2.imdecode(np.fromfile(cpath, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
        else:
            clean_gray[pg] = cv2.imdecode(np.fromfile(find_img(src_dir, pg), dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
        orig_gray[pg] = cv2.imdecode(np.fromfile(find_img(src_dir, pg), dtype=np.uint8), cv2.IMREAD_GRAYSCALE)

    offsets = []
    page_canvases = {}
    for pg, m in blocks:
        uid = m['uid']
        A = make_block(m['columns'], m['size'], m['font_path'], (255, 255, 255, 255) if m['white_text'] else (0, 0, 0, 255),
                       m.get('stroke_width', 0), m['horizontal'], m.get('variation'),
                       stroke_color=tuple(m.get('stroke_color', [0, 0, 0, 255])))[1]
        if list(A.shape) != list(m['alpha_hw']):
            err(f'{uid}: reconstructed alpha {A.shape} != recorded {m["alpha_hw"]}')
        ah, aw = A.shape
        x0, y0 = m['pos']
        r = m['region']
        W = clean_gray[pg].shape[1]; H = clean_gray[pg].shape[0]
        if x0 < 0 or y0 < 0 or x0 + aw > W or y0 + ah > H:
            err(f'{uid}: text bbox outside page')
            continue
        if x0 < r[0] or y0 < r[1] or x0 + aw > r[2] or y0 + ah > r[3]:
            err(f'{uid}: text bbox exceeds its region {r}')
        if uid not in page_canvases:
            page_canvases[pg] = np.zeros((H, W), np.uint8)
        canvas = page_canvases[pg]
        sub_c = canvas[y0:y0 + ah, x0:x0 + aw]
        ov = int((A & (sub_c > 0)).sum())
        if ov > 0:
            err(f'{uid}: ink overlap {ov}px with another block')
        sub_c[A] = 1

        # original center drift
        u = next(x for x in trans[pg] if x['uid'] == uid)
        bs = [ocr[pg][i]['box'] for i in u['ocr_ids']] if pg in ocr else [u['box']]
        bx1, by1 = min(b[0] for b in bs), min(b[1] for b in bs)
        bx2, by2 = max(b[2] for b in bs), max(b[3] for b in bs)
        d = math.hypot(x0 + aw / 2 - (bx1 + bx2) / 2, y0 + ah / 2 - (by1 + by2) / 2)
        offsets.append((round(d, 1), uid, m['size']))
        if d > 80:
            err(f'{uid}: center drift {d:.0f}px from original text box')
        elif d > 40:
            warn(f'{uid}: center drift {d:.0f}px from original text box')

        # contrast check: un-stroked black text must not sit on dark background
        # (white text has black stroke; black text with white stroke is self-protected too)
        if not m['white_text'] and not m['horizontal'] and m.get('stroke_width', 0) == 0:
            sub_g = clean_gray[pg][y0:y0 + ah, x0:x0 + aw]
            dark_frac = float((sub_g[A] < 85).mean())
            if dark_frac > 0.04:
                err(f'{uid}: {dark_frac*100:.1f}% of black-text ink sits on dark pixels (<85)')
            elif dark_frac > 0.01:
                warn(f'{uid}: {dark_frac*100:.1f}% of black-text ink near dark pixels')

    # cleaning changed-outside check
    for pg, cs in clean_stats.items():
        if cs.get('changed_outside_mask', 0) > 0:
            err(f'P{pg}: cleaner modified {cs["changed_outside_mask"]} pixels outside erase mask')

    # Residual text QA: run discriminative text detector on CLEAN pages (never hallucinates on blank images),
    # then run manga-ocr ONLY on candidate boxes overlapping translated units.
    residual_info = []
    review_dir = os.path.join(run_dir, 'qa_review_crops')
    os.makedirs(review_dir, exist_ok=True)
    for fn in os.listdir(review_dir):
        if fn.endswith('_clean.jpg'):
            os.remove(os.path.join(review_dir, fn))

    if not skip_reocr:
        from group_bubbles import box_overlap
        sess = get_det_sess()
        mocr = None
        for pg in pages:
            ts_us = [u for u in trans[pg] if u.get('ts') and str(u.get('zh', '')).strip()]
            # Skipped (ts=False) units intentionally keep their original Japanese; never flag their ink as residual
            skip_boxes = []
            for u in trans[pg]:
                if not u.get('ts') and not u.get('_merged_into') and not u.get('_absorbed_by'):
                    skip_boxes.append(u['box'])
                    if pg in ocr:
                        for oi in u.get('ocr_ids', []):
                            if isinstance(oi, int) and 0 <= oi < len(ocr[pg]):
                                skip_boxes.append(ocr[pg][oi]['box'])
            if not ts_us:
                continue
            cpath = os.path.join(run_dir, 'clean', pg + '.png')
            cbgr = cv2.imdecode(np.fromfile(cpath, dtype=np.uint8), cv2.IMREAD_COLOR)
            H, W = cbgr.shape[:2]
            rgb = cv2.cvtColor(cbgr, cv2.COLOR_BGR2RGB)
            inp = cv2.resize(rgb, (640, 640), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
            inp = np.transpose(inp, (2, 0, 1))[None, ...]
            labels, boxes, scores = sess.run(None, {'images': inp, 'orig_target_sizes': np.array([[W, H]], dtype=np.int64)})
            for i in range(len(scores[0])):
                s = float(scores[0][i])
                lid = int(labels[0][i])
                if s < 0.30 or lid == 0:
                    continue
                b = [float(v) for v in boxes[0][i]]
                area_b = max(1.0, (b[2] - b[0]) * (b[3] - b[1]))
                in_skip = False
                for sb in skip_boxes:
                    area_s = max(1.0, (sb[2] - sb[0]) * (sb[3] - sb[1]))
                    if box_overlap(b, sb) / min(area_b, area_s) >= 0.30:
                        in_skip = True
                        break
                if in_skip:
                    continue
                matched = None
                for u in ts_us:
                    ub = u['box']
                    area_u = max(1.0, (ub[2] - ub[0]) * (ub[3] - ub[1]))
                    ov = box_overlap(b, ub) / min(area_b, area_u)
                    if ov >= 0.25:
                        matched = u
                        break
                if matched is None:
                    continue
                # Physical ink check on clean base: 3+ Japanese glyphs cannot fit inside <2% dark ink.
                # Prevents manga-ocr from hallucinating stock phrases on blank margins/line art.
                bx1, by1 = max(0, int(b[0])), max(0, int(b[1]))
                bx2, by2 = min(W, int(b[2])), min(H, int(b[3]))
                inner_g = clean_gray[pg][by1:by2, bx1:bx2]
                ink_ratio = float((inner_g < 128).mean()) if inner_g.size else 0.0
                if ink_ratio < 0.02:
                    continue
                pad = max(12, int(min(b[2] - b[0], b[3] - b[1]) * 0.2))
                x1, y1 = max(0, int(b[0]) - pad), max(0, int(b[1]) - pad)
                x2, y2 = min(W, int(b[2]) + pad), min(H, int(b[3]) + pad)
                if mocr is None:
                    os.environ.setdefault('HF_HUB_OFFLINE', '1')
                    os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')
                    from ocr_stage import get_mocr
                    mocr = get_mocr()
                pred = mocr(Image.fromarray(rgb[y1:y2, x1:x2]))
                jp_n = len(RE_JP_CHAR.sub('', pred))
                uid = matched['uid']
                residual_info.append(dict(uid=uid, det_score=round(s, 3), pred=pred, n_jp=jp_n, ink_ratio=round(ink_ratio, 4)))
                orig_kana = len(re.findall(r'[\u3040-\u30ff]', matched.get('jp') or ''))
                short_kana_res = (orig_kana <= 3 and jp_n >= 2 and s >= 0.38 and ink_ratio >= 0.035)
                if jp_n >= 3 or short_kana_res:
                    err(f'{uid}: residual Japanese text on cleaned base {pred!r} (det={s:.2f}, ink={ink_ratio:.2f})')
                elif s >= 0.45:
                    warn(f'{uid}: small text-like detection on cleaned base (det={s:.2f}, ocr={pred!r}), verify visually')
                o_c = orig_gray[pg][y1:y2, x1:x2]
                c_g = clean_gray[pg][y1:y2, x1:x2]
                comp = np.hstack([o_c, np.full((o_c.shape[0], 8), 255, np.uint8), c_g])
                Image.fromarray(comp).save(os.path.join(review_dir, f'{uid}_{i}_clean.jpg'))

    offsets.sort(reverse=True)
    info = dict(errors=len(errors), warnings=len(warnings), blocks=len(blocks),
                max_center_offset=offsets[:10], residual_ocr=residual_info)
    summary = (f'# QA report v2\n\n- blocks: {len(blocks)}; errors: {len(errors)}; warnings: {len(warnings)}\n'
               f'- max center drift: {offsets[0][0] if offsets else 0}px\n\n' + '\n'.join(report))
    open(os.path.join(run_dir, 'QA_report.md'), 'w', encoding='utf-8').write(summary)
    json.dump(dict(info=info, errors=errors, warnings=warnings),
              open(os.path.join(run_dir, 'qa_result.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print(summary)
    return len(errors)
