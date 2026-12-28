# -*- coding: utf-8 -*-
"""Group OCR text boxes into bubble-level translation units using bubble label-0 boxes."""
import json, os, math

def box_overlap(a, b):
    x1 = max(a[0], b[0]); y1 = max(a[1], b[1])
    x2 = min(a[2], b[2]); y2 = min(a[3], b[3])
    if x2 <= x1 or y2 <= y1:
        return 0
    return (x2 - x1) * (y2 - y1)

def union_boxes(boxes):
    return [min(b[0] for b in boxes), min(b[1] for b in boxes),
            max(b[2] for b in boxes), max(b[3] for b in boxes)]

def order_boxes_vertical(boxes, texts):
    """Sort boxes in Japanese vertical reading order: columns right->left, top->bottom."""
    items = sorted(zip(boxes, texts), key=lambda t: -(t[0][0] + t[0][2]) / 2)
    if not items:
        return [], []
    med_w = sorted(b[2] - b[0] for b, _ in items)[len(items) // 2]
    cols = []  # each: [mean_cx, [(box, text), ...]]
    for b, t in items:
        cx = (b[0] + b[2]) / 2
        placed = False
        for col in cols:
            # horizontal overlap or very close centers -> same column
            col_x1 = min(x[0][0] for x in col[1]); col_x2 = max(x[0][2] for x in col[1])
            hov = max(0, min(b[2], col_x2) - max(b[0], col_x1))
            if hov >= 0.35 * min(b[2] - b[0], col_x2 - col_x1) or abs(cx - col[0]) < 0.55 * med_w:
                col[1].append((b, t))
                col[0] = sum((x[0][0] + x[0][2]) / 2 for x in col[1]) / len(col[1])
                placed = True
                break
        if not placed:
            cols.append([cx, [(b, t)]])
    cols.sort(key=lambda c: -c[0])
    ordered = []
    for col in cols:
        col[1].sort(key=lambda x: x[0][1])
        ordered.extend(col[1])
    return [x[0] for x in ordered], [x[1] for x in ordered]

def _effective_len(s):
    """Count effective vertical glyph slots: kana/kanji = 1, runs of dots/ellipsis = 1 per 2-3 dots."""
    import re
    s = s.replace(' ', '')
    # collapse runs of dots into 1 slot per ~2.5 dots (e.g. ．．． -> 1 slot)
    s = re.sub(r'[\.．・]{2,}', lambda m: '…' * max(1, round(len(m.group(0)) / 2.5)), s)
    n = 0.0
    for ch in s:
        if ch in '…—':
            n += 0.5
        elif ch in '，。、！？：「」『』（）〈〉':
            n += 0.5
        else:
            n += 1.0
    return max(1.0, n)


def estimate_em(boxes, texts):
    """Estimate original font size from column geometry (dot-runs weighted like vertical ellipsis)."""
    if not boxes:
        return 32.0
    # union box for group
    x1 = min(b[0] for b in boxes); y1 = min(b[1] for b in boxes)
    x2 = max(b[2] for b in boxes); y2 = max(b[3] for b in boxes)
    w, h = x2 - x1, y2 - y1
    n = max(1.0, sum(_effective_len(t) for t in texts))
    if w > h * 1.4:  # horizontal
        return max(14.0, min(h * 0.85, w / n * 1.15))
    best = 0.0
    for c in range(1, 9):
        rows = math.ceil(n / c)
        best = max(best, min(w / c, h / max(1, rows)))
    return max(14.0, min(72.0, best))

def group_page(page, ocr_list, det_list, skip_indices=None):
    skip_indices = skip_indices or set()
    bubbles = [r['box'] for r in det_list if r['label_id'] == 0]
    groups_map = {}
    for item in ocr_list:
        i = item['index'] if 'index' in item else item['i']
        if i in skip_indices:
            continue
        b = item['box']
        cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
        area_b = (b[2] - b[0]) * (b[3] - b[1])
        best_b, best_key = None, None
        for bi, bb in enumerate(bubbles):
            in_c = (bb[0] <= cx <= bb[2]) and (bb[1] <= cy <= bb[3])
            ov_ratio = box_overlap(b, bb) / max(1, area_b)
            if in_c or ov_ratio >= 0.55:
                score = area_b / max(1, (bb[2] - bb[0]) * (bb[3] - bb[1]))
                if best_key is None or score > best_key[0]:
                    best_key = (score,)
                    best_b = bi
        # keep text_free as individual unless explicitly inside a bubble? text_free outside bubble boxes stays free
        if best_b is not None and (item.get('label') == 'text_bubble' or box_overlap(b, bubbles[best_b]) / max(1, area_b) >= 0.8):
            key = ('b', best_b)
        else:
            key = ('f', i)
        groups_map.setdefault(key, []).append(item)

    units = []
    for key, items in groups_map.items():
        items = sorted(items, key=lambda x: x['index'])
        bs = [it['box'] for it in items]
        ts = [it.get('text', '') for it in items]
        ob, otexts = order_boxes_vertical(bs, ts)
        # preserve original indices aligned with ordered text
        pair_sorted = []
        for b, t in zip(ob, otexts):
            for it in items:
                if it['box'] == b and it['text'] == t and it not in pair_sorted:
                    pair_sorted.append(it)
                    break
        ids = [it['index'] for it in pair_sorted]
        jps = [it.get('text', '') for it in pair_sorted]
        ub = union_boxes(bs)
        kind = 'bubble' if key[0] == 'b' else 'free'
        bub_box = bubbles[key[1]] if kind == 'bubble' else None
        est = estimate_em(ob, otexts)
        target = round(est * 0.90 * 0.92) - 2 if kind == 'bubble' else round(est * 0.90)
        group_id = f'b{key[1]}' if kind == 'bubble' else f'f{ids[0]}'
        units.append(dict(
            uid=f'{page}_u{len(units):02d}', group_id=group_id, kind=kind, ocr_ids=ids,
            box=ub, bubble_box=bub_box, jp_parts=jps, jp=''.join(jps),
            labels=[it.get('label') for it in pair_sorted],
            est=round(est, 1), target=max(14, target),
        ))
    # page reading order: group into horizontal panel bands (y overlap), bands top->bottom, within band right->left
    bands = []
    for u in sorted(units, key=lambda x: x['box'][1]):
        b = u['box']
        cy = (b[1] + b[3]) / 2
        placed = False
        for band in bands:
            by1, by2 = band['y1'], band['y2']
            # overlaps vertically with band's middle region -> same panel band
            if b[1] < by2 - 0.25 * (b[3] - b[1]) and b[3] > by1 + 0.25 * (b[3] - b[1]):
                band['items'].append(u)
                band['y1'] = min(by1, b[1]); band['y2'] = max(by2, b[3])
                placed = True
                break
        if not placed:
            bands.append(dict(y1=b[1], y2=b[3], items=[u]))
    bands.sort(key=lambda b: b['y1'])
    ordered_units = []
    for band in bands:
        ordered_units.extend(sorted(band['items'], key=lambda u: -(u['box'][0] + u['box'][2]) / 2))
    units = ordered_units
    for k, u in enumerate(units):
        u['uid'] = f'{page}_u{k:02d}'
    return units

def run_group(ocr_json, det_json, out_json, skip_map=None):
    ocr = json.load(open(ocr_json, encoding='utf-8'))
    det = json.load(open(det_json, encoding='utf-8'))
    skip_map = skip_map or {}
    out = {}
    for pg in sorted(ocr.keys()):
        out[pg] = group_page(pg, ocr[pg], det.get(pg, []), skip_map.get(pg))
    json.dump(out, open(out_json, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print('saved', out_json, 'total units:', sum(len(v) for v in out.values()))
    return out

if __name__ == '__main__':
    import sys
    run_group(sys.argv[1], sys.argv[2], sys.argv[3])
