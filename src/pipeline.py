# -*- coding: utf-8 -*-
"""Unified stage-cached manga translation/typesetting pipeline (self-contained toolkit version).

Importable API:
  run_prepare(work_root, src, profile, ch, redo=False)
  clean_pages(work_root, src, pages=None)
  run_finish(work_root, src, profile, ch, title=None, redo_clean=False, out_dir=None,
             extras_dir=None, skip_qa_ocr=False, overrides=None) -> dict

Also keeps CLI compatibility (--stage prepare|finish).
PDF naming: <manga_name>_第<ch>话——<title>.pdf
"""
import os, sys, json, time, argparse, re, shutil
sys.dont_write_bytecode = True
import bootstrap
import numpy as np
import cv2
from PIL import Image, ImageDraw

from detect_full import run_detect
from ocr_stage import run_ocr_stage
from group_bubbles import run_group
from run_clean import run_clean
from layout_v2 import run_layout
from qa_v2 import run_qa

ROOT = bootstrap.ROOT


def find_img(d, name):
    for ext in ('.png', '.jpg', '.webp'):
        p = os.path.join(d, name + ext)
        if os.path.exists(p):
            return p
    raise FileNotFoundError(os.path.join(d, name))


def estimate_white_text_flag(gray, box):
    x1, y1, x2, y2 = [int(v) for v in box]
    r = gray[max(0, y1):y2, max(0, x1):x2]
    if r.size == 0:
        return False
    bg = cv2.medianBlur(r, 21)
    bg_med = float(np.median(bg))
    return bg_med < 115


def _source_signature(src):
    exts = ('.png', '.jpg', '.webp')
    files = sorted(f for f in os.listdir(src) if f.lower().endswith(exts) and f[:2].isdigit()) if os.path.isdir(src) else []
    return [(f, int(os.path.getsize(os.path.join(src, f)))) for f in files]


def run_prepare(work_root, src, profile=None, ch='1', redo=False):
    t0 = time.time()
    os.makedirs(work_root, exist_ok=True)
    det_json = os.path.join(work_root, 'det_full.json')
    ocr_json = os.path.join(work_root, 'ocr.json')
    units_json = os.path.join(work_root, 'units_draft.json')
    sig_path = os.path.join(work_root, 'prepare_src_sig.json')
    src_sig = _source_signature(src)
    prev_sig = json.load(open(sig_path, encoding='utf-8')) if os.path.exists(sig_path) else None
    if prev_sig != src_sig and os.path.exists(det_json):
        print('[cache] 源图已变化或签名缺失，自动强制重做 prepare', flush=True)
        redo = True

    if not os.path.exists(det_json) or redo:
        run_detect(src, det_json, bootstrap.DETECTOR_PATH)
    else:
        print('[cache] det_full.json')

    if not os.path.exists(ocr_json) or redo:
        run_ocr_stage(src, det_json, ocr_json)
    else:
        print('[cache] ocr.json')

    units = run_group(ocr_json, det_json, units_json)

    trans = {}
    sheet_lines = [f'# Chapter {ch} translation sheet (ordered by estimated reading order)\n']
    for pg in sorted(units.keys()):
        im_g = cv2.imdecode(np.fromfile(find_img(src, pg), dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
        trans[pg] = []
        if units[pg]:
            sheet_lines.append(f'\n## Page {pg}\n')
        for u in units[pg]:
            x1, y1, x2, y2 = u['box']
            w, h = x2 - x1, y2 - y1
            wt = estimate_white_text_flag(im_g, u['box'])
            horiz = (u['kind'] == 'free' and w > h * 1.6)
            only_dots = not re.sub(r'[\s\.．…・]', '', u['jp'])
            ts_init = not only_dots
            item = dict(
                uid=u['uid'], group_id=u['group_id'], ocr_ids=u['ocr_ids'], kind=u['kind'],
                box=u['box'], bubble_box=u['bubble_box'], target=u['target'],
                jp=u['jp'], zh='', ts=ts_init,
                horizontal=horiz, white_text=wt, stroke_white=False,
                mode_hint='white_text' if wt else 'auto',
                is_title=False, h_target=max(22, min(42, int(h * 0.5))) if horiz else u['target'],
            )
            trans[pg].append(item)
            tag = '' if ts_init else ' [SUGGEST_SKIP]'
            sheet_lines.append(f"- {u['uid']} [{u['kind'][0]}|t{u['target']}]{tag} JP: {u['jp']}")

    meta_path = os.path.join(work_root, 'meta.json')
    meta = json.load(open(meta_path, encoding='utf-8')) if os.path.exists(meta_path) else {}
    meta.update(src=os.path.abspath(src), ch=str(ch))
    if isinstance(profile, str):
        meta['profile'] = os.path.abspath(profile)
    json.dump(meta, open(meta_path, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)

    draft_path = os.path.join(work_root, 'translations_draft.json')
    json.dump(trans, open(draft_path, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    final_trans_path = os.path.join(work_root, 'translations.json')
    if not os.path.exists(final_trans_path):
        json.dump(trans, open(final_trans_path, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)

    open(os.path.join(work_root, 'translation_sheet.txt'), 'w', encoding='utf-8').write('\n'.join(sheet_lines))

    pages = sorted(trans.keys())
    thumbs = []
    for pg in pages:
        im = Image.open(find_img(src, pg)).convert('RGB')
        th = 480
        tw = int(im.width * th / im.height)
        t = im.resize((tw, th), Image.LANCZOS)
        canvas = Image.new('RGB', (t.width, t.height + 28), 'white')
        canvas.paste(t, (0, 28))
        ImageDraw.Draw(canvas).text((8, 4), f'Page {pg} ({im.width}x{im.height})', fill='red')
        thumbs.append(canvas)
    cols = 5
    rows = (len(thumbs) + cols - 1) // cols if pages else 0
    if thumbs:
        cw = max(t.width for t in thumbs)
        sheet = Image.new('RGB', (cw * cols, 508 * rows), 'white')
        for i, t in enumerate(thumbs):
            sheet.paste(t, ((i % cols) * cw, (i // cols) * 508))
        sheet.save(os.path.join(work_root, 'raw_contact.jpg'), quality=88)

    json.dump(src_sig, open(sig_path, 'w', encoding='utf-8'), ensure_ascii=False)
    n_ts = sum(1 for us in trans.values() for u in us if u['ts'])
    dt = round(time.time() - t0, 2)
    print(f'PREPARE DONE in {dt}s: pages={len(trans)} total_units={sum(len(v) for v in trans.values())} suggested_ts={n_ts}', flush=True)
    return dict(pages=len(trans), total_units=sum(len(v) for v in trans.values()), seconds=dt, work_root=work_root)


def clean_pages(work_root, src, pages=None):
    trans_json = os.path.join(work_root, 'translations.json')
    ocr_json = os.path.join(work_root, 'ocr.json')
    run_clean(src, trans_json, work_root, bootstrap.LAMA_PATH, ocr_json,
              only_pages=set(pages) if pages else None)


def run_finish(work_root, src, profile, ch, title=None, redo_clean=False, out_dir=None,
               extras_dir=None, skip_qa_ocr=False, overrides=None):
    t0 = time.time()
    profile_d = bootstrap.load_profile(profile)
    mname = profile_d['name']
    trans_json = os.path.join(work_root, 'translations.json')
    ocr_json = os.path.join(work_root, 'ocr.json')

    meta_path = os.path.join(work_root, 'meta.json')
    meta = json.load(open(meta_path, encoding='utf-8')) if os.path.exists(meta_path) else {}
    title = title or meta.get('title')
    if title == '预览' and meta.get('title'):
        title = meta['title']
    if not title:
        raise RuntimeError('缺少标题：请传 title 参数，或在审校页/翻译结果中提供本话中文标题')
    ch_label = str(ch).strip()
    try:
        if '.' in ch_label:
            ch_label = str(float(ch_label)).rstrip('0').rstrip('.')
        else:
            ch_label = str(int(ch_label))
    except Exception:
        pass
    title = re.sub(r'^第\d+(?:\.\d+)?话\s*', '', str(title)).strip() or str(title).strip()
    meta['title'] = title
    json.dump(meta, open(meta_path, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)

    if redo_clean or not os.path.exists(os.path.join(work_root, 'clean')):
        clean_pages(work_root, src, pages=None)
    else:
        print('[cache] clean base reused (redo_clean=False)')

    overrides_path = os.path.join(work_root, 'auto_overrides.json')
    if os.path.exists(overrides_path):
        os.remove(overrides_path)
    ov_arg = overrides

    errs = 0
    for rnd in range(3):
        run_layout(src, trans_json, work_root, profile_d, overrides_json=ov_arg)
        errs = run_qa(src, trans_json, work_root, profile_d, ocr_json, skip_reocr=skip_qa_ocr)
        if errs == 0:
            break
        if rnd < 2:
            qr = json.load(open(os.path.join(work_root, 'qa_result.json'), encoding='utf-8'))
            lm = json.load(open(os.path.join(work_root, 'layout_metrics.json'), encoding='utf-8'))
            tr = json.load(open(trans_json, encoding='utf-8'))
            known_uids = {u['uid']: u for us in tr.values() for u in us}
            failed_uids = set()
            for f in lm.get('failures', []):
                if f and isinstance(f[0], str):
                    failed_uids.add(f[0])
            for e in qr.get('errors', []):
                low = e.lower()
                if 'residual' in low or 'japanese' in low:
                    continue
                for uid in known_uids:
                    if uid in e:
                        failed_uids.add(uid)
            ov = json.load(open(ov_arg, encoding='utf-8')) if (ov_arg and os.path.exists(ov_arg)) else {}
            for uid in failed_uids:
                cur_t = ov[uid][0] if (uid in ov and ov[uid] and ov[uid][0]) else known_uids[uid]['target']
                new_t = max(12, int(round(cur_t * 0.88)))
                ov[uid] = [new_t]
            if not ov:
                break
            ov_arg = overrides_path
            json.dump(ov, open(ov_arg, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
            print(f'[auto-retry] round {rnd+1}: reducing target size for {len(failed_uids)} flagged units and re-laying out')

    cfg = bootstrap.load_config()
    out_dir = bootstrap.resolve_root_path(out_dir or cfg.get('out_dir', 'output/pdf'))
    extras_dir = bootstrap.resolve_root_path(extras_dir or cfg.get('extras_dir', 'output'))
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(extras_dir, exist_ok=True)

    ch_int = ch_label
    safe_title = re.sub(r'[\\/:*?"<>|]', '', str(title)).strip() or f'第{ch_label}话'
    safe_name = re.sub(r'[\\/:*?"<>|]', '', str(mname)).strip()
    pdf_name = f'{safe_name}_第{ch_label}话——{safe_title}.pdf'
    pdf_path = os.path.join(out_dir, pdf_name)
    pages = sorted(p for p in os.listdir(os.path.join(work_root, 'translated')) if p.endswith('.png'))
    if not pages:
        raise RuntimeError(f'排版输出目录为空，无法导出 PDF：{os.path.join(work_root, "translated")}')
    ims = [Image.open(os.path.join(work_root, 'translated', p)).convert('RGB') for p in pages]
    ims[0].save(pdf_path, save_all=True, append_images=ims[1:], resolution=150.0, quality=92)

    tr = json.load(open(trans_json, encoding='utf-8'))
    lines = [f'# 《{mname}》第{ch_label}话 {title} — 双语对照\n']
    for pg in sorted(tr):
        us = [u for u in tr[pg] if u.get('ts') and str(u.get('zh', '')).strip()]
        if not us:
            continue
        lines.append(f'\n## 第{int(pg)}页\n')
        for u in us:
            lines.append(f'- 日：{u.get("jp", "")}\n  中：{u["zh"]}')
    md_path = os.path.join(extras_dir, f'{mname}_第{ch_label}话——{safe_title}_双语对照.md')
    open(md_path, 'w', encoding='utf-8').write('\n'.join(lines))
    ov_path = os.path.join(extras_dir, f'{mname}_第{ch_label}话——{safe_title}_总览.jpg')
    full_contact = os.path.join(work_root, 'full_contact.jpg')
    if os.path.exists(full_contact):
        shutil.copy(full_contact, ov_path)

    qr_path = os.path.join(work_root, 'qa_result.json')
    qa_errors, qa_warnings = errs, 0
    if os.path.exists(qr_path):
        qr = json.load(open(qr_path, encoding='utf-8'))
        qa_errors = len(qr.get('errors', []))
        qa_warnings = len(qr.get('warnings', []))
    qa_md_path = os.path.join(work_root, 'QA_report.md')
    qa_text = open(qa_md_path, encoding='utf-8').read() if os.path.exists(qa_md_path) else ''

    dt = round(time.time() - t0, 2)
    print(f'FINISH DONE in {dt}s | QA errors={qa_errors} warnings={qa_warnings}')
    print('PDF:', pdf_path)
    return dict(pdf=pdf_path, transcript=md_path, overview=ov_path,
                qa_errors=qa_errors, qa_warnings=qa_warnings, qa_text=qa_text, seconds=dt)


class _CompatArgs:
    def __init__(self, **kw):
        self.__dict__.update(kw)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--profile', required=True)
    ap.add_argument('--ch', required=True)
    ap.add_argument('--src', required=True)
    ap.add_argument('--work-root', required=True)
    ap.add_argument('--out-dir', default=None)
    ap.add_argument('--extras-dir', default=None)
    ap.add_argument('--title', default=None)
    ap.add_argument('--stage', choices=['prepare', 'finish'], required=True)
    ap.add_argument('--redo', action='store_true')
    ap.add_argument('--redo-clean', action='store_true')
    ap.add_argument('--overrides', default=None)
    ap.add_argument('--skip-qa-ocr', action='store_true')
    args = ap.parse_args()
    if args.stage == 'prepare':
        run_prepare(args.work_root, args.src, args.profile, args.ch, redo=args.redo)
    else:
        run_finish(args.work_root, args.src, args.profile, args.ch, title=args.title,
                   redo_clean=args.redo_clean, out_dir=args.out_dir, extras_dir=args.extras_dir,
                   skip_qa_ocr=args.skip_qa_ocr, overrides=args.overrides)


if __name__ == '__main__':
    main()
