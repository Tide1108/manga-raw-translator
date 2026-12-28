# -*- coding: utf-8 -*-
"""Clean all pages for a chapter given translations JSON (only ts=True units)."""
import sys, os, json, time, warnings
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bootstrap  # noqa
import numpy as np
import cv2
from cleaner import LamaInpainter

_LAMA_CACHE = {}


def get_lama(model_path):
    lama = _LAMA_CACHE.get(model_path)
    if lama is None:
        _LAMA_CACHE.clear()
        _LAMA_CACHE[model_path] = LamaInpainter(model_path)
        lama = _LAMA_CACHE[model_path]
    return lama


def build_page_clean_spec(page_units, page_ocr):
    """Build (items, protected_boxes) for smart page cleaner.

    - items: one per surviving ts=True unit's constituent OCR box (exact production erasure targets).
    - protected_boxes: OCR boxes (and fallback unit boxes) belonging to ts=False units that are not
      actively erased by any ts=True unit (never touch skipped bubbles / kept SFX / logos).
    """
    items = []
    page_units = page_units or []
    page_ocr = page_ocr or []
    active_erased_ocr_ids = set()
    for u in page_units:
        if u.get('ts') and str(u.get('zh', '')).strip():
            active_erased_ocr_ids.update(u.get('ocr_ids', []))

    protected_boxes = []
    seen_prot_box = set()
    for u in page_units:
        if u.get('ts') or u.get('_merged_into') or u.get('_absorbed_by'):
            continue
        ids = u.get('ocr_ids', [])
        for oi in ids:
            if oi in active_erased_ocr_ids:
                continue
            if isinstance(oi, int) and 0 <= oi < len(page_ocr):
                b = page_ocr[oi]['box']
                key = tuple(int(round(v)) for v in b)
                if key not in seen_prot_box:
                    seen_prot_box.add(key)
                    protected_boxes.append({'box': b, 'mode_hint': u.get('mode_hint', 'auto'),
                                            'white_text': bool(u.get('white_text')),
                                            'kind': u.get('kind', 'free'),
                                            'jp': u.get('jp', ''),
                                            'bubble_box': u.get('bubble_box')})
        if not ids:
            key = tuple(int(round(v)) for v in u['box'])
            if key not in seen_prot_box:
                seen_prot_box.add(key)
                protected_boxes.append({'box': u['box'], 'mode_hint': u.get('mode_hint', 'auto'),
                                        'white_text': bool(u.get('white_text')),
                                        'kind': u.get('kind', 'free'),
                                        'jp': u.get('jp', ''),
                                        'bubble_box': u.get('bubble_box')})

    for u in page_units:
        if not u.get('ts') or not str(u.get('zh', '')).strip():
            continue
        ids = list(u.get('ocr_ids', []))
        if not ids:
            ids = [None]  # fallback: use unit box once
        for oi in ids:
            hint = u.get('mode_hint', 'auto')
            if u.get('kind') == 'bubble' and not u.get('white_text') and hint == 'auto':
                hint = 'black_text'
            b = page_ocr[oi]['box'] if (isinstance(oi, int) and 0 <= oi < len(page_ocr)) else u['box']
            otext = page_ocr[oi].get('text', '') if (isinstance(oi, int) and 0 <= oi < len(page_ocr)) else ''
            items.append({'id': f"{u['uid']}_{oi if oi is not None else 'box'}", 'uid': u['uid'],
                          'box': b, 'mode_hint': hint, 'white_text': bool(u.get('white_text')),
                          'kind': u.get('kind', 'free'), 'bubble_box': u.get('bubble_box'),
                          'jp': u.get('jp', ''), 'ocr_text': otext,
                          'horizontal': bool(u.get('horizontal'))})
    return items, protected_boxes


def run_clean(src_dir, trans_json, run_dir, model_path, ocr_json=None, only_pages=None):
    clean_dir = os.path.join(run_dir, 'clean')
    mask_dir = os.path.join(run_dir, 'mask')
    os.makedirs(clean_dir, exist_ok=True)
    os.makedirs(mask_dir, exist_ok=True)
    trans = json.load(open(trans_json, encoding='utf-8'))
    ocr = json.load(open(ocr_json, encoding='utf-8')) if (ocr_json and os.path.exists(ocr_json)) else {}
    lama = get_lama(model_path)

    stats_path = os.path.join(run_dir, 'clean_stats.json')
    stats_out = json.load(open(stats_path, encoding='utf-8')) if (only_pages and os.path.exists(stats_path)) else {}
    t_all = time.time()
    for pg in sorted(trans.keys()):
        if only_pages and pg not in only_pages:
            continue
        src_path = None
        for ext in ('.jpg', '.png', '.webp'):
            cand = os.path.join(src_dir, pg + ext)
            if os.path.exists(cand):
                src_path = cand
                break
        if not src_path:
            continue
        img = cv2.imdecode(np.fromfile(src_path, dtype=np.uint8), cv2.IMREAD_COLOR)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        H, W = gray.shape
        items, protected_boxes = build_page_clean_spec(trans[pg], ocr.get(pg, []))
        t0 = time.time()
        if items:
            clean, mask, st = lama.clean_image(img, gray, items, protected_boxes=protected_boxes)
        else:
            clean, mask = img.copy(), np.zeros((H, W), np.uint8)
            st = dict(modes={}, lama_crops=0, mask_pixels=0, changed_outside_mask=0)
        cv2.imencode('.png', clean)[1].tofile(os.path.join(clean_dir, pg + '.png'))
        cv2.imencode('.png', mask)[1].tofile(os.path.join(mask_dir, pg + '.png'))
        unit_modes = {}
        for uid in sorted(set(it['uid'] for it in items)):
            unit_modes[uid] = [m for k, m in st['modes'].items() if k.startswith(uid + '_')]
        st['unit_modes'] = unit_modes
        st['time_s'] = round(time.time() - t0, 2)
        st['wh'] = [W, H]
        stats_out[pg] = st
        print(f'P{pg}: boxes={len(items)} lama_crops={st["lama_crops"]} off={st.get("continuity_offset", 0)} '
              f'plane={st.get("continuity_plane", 0)} time={st["time_s"]}s changed_outside={st["changed_outside_mask"]}', flush=True)

    json.dump(stats_out, open(os.path.join(run_dir, 'clean_stats.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print('ALL CLEAN DONE in', round(time.time() - t_all, 1), 's', flush=True)

if __name__ == '__main__':
    run_clean(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5] if len(sys.argv) > 5 else None)
