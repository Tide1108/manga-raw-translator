# -*- coding: utf-8 -*-
"""Run comic-text-and-bubble-detector and KEEP bubble boxes (label 0)."""
import os, sys, json, glob
import bootstrap  # noqa: F401
import numpy as np
import cv2
import onnxruntime as ort

def run_detect(src_dir, out_json, model_path):
    sess = ort.InferenceSession(model_path, providers=['CPUExecutionProvider'])
    classes = {0: 'bubble', 1: 'text_bubble', 2: 'text_free'}
    allres = {}
    paths = sorted(glob.glob(os.path.join(src_dir, '*.jpg')) + glob.glob(os.path.join(src_dir, '*.png')))
    paths = [p for p in paths if os.path.basename(p)[:2].isdigit()]
    for path in paths:
        name = os.path.basename(path).split('.')[0]
        im = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
        h, w = im.shape[:2]
        rgb = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
        inp = cv2.resize(rgb, (640, 640), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        inp = np.transpose(inp, (2, 0, 1))[None, ...]
        labels, boxes, scores = sess.run(None, {'images': inp, 'orig_target_sizes': np.array([[w, h]], dtype=np.int64)})
        res = []
        for i in range(len(scores[0])):
            if float(scores[0][i]) < 0.30:
                continue
            lab = int(labels[0][i])
            x1, y1, x2, y2 = [float(v) for v in boxes[0][i]]
            x1, y1 = max(0.0, x1), max(0.0, y1)
            x2, y2 = min(float(w), x2), min(float(h), y2)
            res.append(dict(label=classes.get(lab, str(lab)), label_id=lab, score=round(float(scores[0][i]), 3),
                            box=[round(x1), round(y1), round(x2), round(y2)]))
        res.sort(key=lambda r: (r['box'][1], r['box'][0]))
        allres[name] = res
        n_bub = sum(1 for r in res if r['label_id'] == 0)
        n_txt = len(res) - n_bub
        print(f'{name}: size={w}x{h} bubbles={n_bub} text={n_txt}', flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(out_json)), exist_ok=True)
    json.dump(allres, open(out_json, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print('saved', out_json)

if __name__ == '__main__':
    src, out_json, model_path = sys.argv[1], sys.argv[2], sys.argv[3]
    run_detect(src, out_json, model_path)
