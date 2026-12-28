# -*- coding: utf-8 -*-
"""Run NMS on non-bubble detections and manga-ocr per text box -> ocr.json"""
import os, sys, json, glob, time, warnings
warnings.filterwarnings('ignore')
sys.dont_write_bytecode = True
import bootstrap  # noqa: F401
import numpy as np
import cv2
import bootstrap

_MOCR = None


def get_mocr():
    global _MOCR
    if _MOCR is None:
        os.environ['HF_HUB_OFFLINE'] = '1'
        os.environ['TRANSFORMERS_OFFLINE'] = '1'
        from manga_ocr import MangaOcr
        _MOCR = MangaOcr(bootstrap.MOCR_DIR, force_cpu=True)
    return _MOCR


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua else 0


def nms(dets, thr=0.5):
    dets = sorted(dets, key=lambda d: -d['score'])
    keep = []
    for d in dets:
        if all(iou(d['box'], k['box']) < thr for k in keep):
            keep.append(d)
    return keep


def find_img(src_dir, pg):
    for ext in ('.png', '.jpg', '.webp'):
        p = os.path.join(src_dir, pg + ext)
        if os.path.exists(p):
            return p
    raise FileNotFoundError(os.path.join(src_dir, pg))


def run_ocr_stage(src_dir, det_json, out_json, only_pages=None):
    det = json.load(open(det_json, encoding='utf-8'))
    from PIL import Image
    mocr = get_mocr()

    result = json.load(open(out_json, encoding='utf-8')) if (only_pages and os.path.exists(out_json)) else {}
    t_all = time.time()
    for pg in sorted(det.keys()):
        if only_pages and pg not in only_pages:
            continue
        im = cv2.imdecode(np.fromfile(find_img(src_dir, pg), dtype=np.uint8), cv2.IMREAD_COLOR)
        text_dets = [d for d in det[pg] if d['label_id'] != 0]
        clean = nms(text_dets, 0.5)
        clean = sorted(clean, key=lambda d: (round((d['box'][1] + d['box'][3]) / 2 / 150), -((d['box'][0] + d['box'][2]) / 2)))
        entries = []
        for i, d in enumerate(clean):
            x1, y1, x2, y2 = [int(round(v)) for v in d['box']]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(im.shape[1], x2), min(im.shape[0], y2)
            crop = im[y1:y2, x1:x2]
            rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
            txt = mocr(Image.fromarray(rgb)) if rgb.size else ''
            entries.append(dict(index=i, box=[x1, y1, x2, y2], label=d['label'], score=d['score'], text=txt))
        result[pg] = entries
        print(f'OCR P{pg}: {len(entries)} boxes ({round(time.time()-t_all,1)}s elapsed)', flush=True)
    json.dump(result, open(out_json, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print('OCR saved', out_json, flush=True)
    return result


if __name__ == '__main__':
    run_ocr_stage(sys.argv[1], sys.argv[2], sys.argv[3])
