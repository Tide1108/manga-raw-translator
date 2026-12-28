# -*- coding: utf-8 -*-
"""Single-chapter robust translation worker.

Pipeline: run_prepare -> translate_work_root (per-page cache + retry failed pages)
-> deterministic polarity/style post-fixes -> run_finish -> up to 2 local QA repair
rounds (zero extra API calls for non-text fixes) -> chapter_result.json.

Exit codes:
  0  = finished and QA errors == 0
  20 = finished but QA/layout issues remain after local self-repair
  11 = API translation pages still failing after retries
  12 = prepare stage failed
  21 = finish stage raised an exception
  other = unexpected error

Can be used as a module (`run_chapter(...) -> (exit_code, result_dict)`) or CLI
(`python -m src.chapter_worker ...`).
"""
import argparse
import collections
import json
import os
import re
import sys
import time
import traceback
import unicodedata
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import bootstrap  # noqa: E402

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import pipeline  # noqa: E402
import translator as tr_mod  # noqa: E402

# Common scanlation footer watermark/domain fragments (never erase real story text with these)
WATERMARK_DOMAIN_RE = re.compile(r"(\.com\b|\.se\b|\.net\b|\.mobi\b|\.org\b|raw\.com|dl-?raw)")
WATERMARK_LITERAL_RE = re.compile(r"(gomu|mura|mawic|dl-?raw|raw\.com|w\.com|yuram)")


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def write_json(p, obj):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, p)


def img_gray(src, pg):
    p = Path(pipeline.find_img(str(src), str(pg)))
    return cv2.imdecode(np.fromfile(str(p), dtype=np.uint8), cv2.IMREAD_GRAYSCALE)


def box_med(gray, box):
    x1, y1, x2, y2 = [int(round(v)) for v in box]
    r = gray[max(0, y1):min(gray.shape[0], y2), max(0, x1):min(gray.shape[1], x2)]
    return float(np.median(r)) if r.size else 255.0


def ring_med(gray, box, pad=25):
    x1, y1, x2, y2 = [int(round(v)) for v in box]
    H, W = gray.shape
    r = gray[max(0, y1 - pad):min(H, y2 + pad), max(0, x1 - pad):min(W, x2 + pad)]
    return float(np.median(r)) if r.size else 255.0


def norm_jp(s):
    return re.sub(r"[\s「」『』“”\"'、。，,.…．・！？!?]", "", s or "")


def ocr_score_of(u, page_ocr):
    scores = []
    for oi in u.get("ocr_ids", []):
        if isinstance(oi, int) and 0 <= oi < len(page_ocr or []):
            try:
                scores.append(float(page_ocr[oi].get("score", 1.0)))
            except Exception:
                pass
    return min(scores) if scores else 1.0


def is_stylized_outline_sfx(gray, box, ocr_score, u):
    """Deterministic signature of hand-drawn hollow outlined SFX / symbol bubbles that OCR guessed.

    Signature: low OCR confidence (<0.40), kind=bubble, dark glyph ratio low (<0.28 -> hollow outlines),
    and a dominant dark connected component spanning beyond OCR box in BOTH dimensions (>1.30x width
    and >1.05x height, i.e. outlined stems touching surrounding line art/walls).
    """
    if u.get("white_text") or u.get("kind") != "bubble" or ocr_score >= 0.40:
        return False
    nj = norm_jp(u.get("jp") or "")
    if len(nj) > 5:
        return False
    x1, y1, x2, y2 = [int(round(v)) for v in box]
    H, W = gray.shape
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(W, x2), min(H, y2)
    bw, bh = x2 - x1, y2 - y1
    if bw < 8 or bh < 8:
        return False
    sub = gray[y1:y2, x1:x2]
    if float((sub < 120).mean()) >= 0.28:
        return False
    gx1, gy1, gx2, gy2 = max(0, x1 - 25), max(0, y1 - 25), min(W, x2 + 25), min(H, y2 + 25)
    gp = (gray[gy1:gy2, gx1:gx2] < 120).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(gp, 8)
    max_rw, max_rh = 0.0, 0.0
    for k in range(1, n):
        in_px = int((lab[(y1 - gy1):(y2 - gy1), (x1 - gx1):(x2 - gx1)] == k).sum())
        if in_px >= 15:
            kw, kh = int(st[k][2]), int(st[k][3])
            max_rw = max(max_rw, kw / float(bw))
            max_rh = max(max_rh, kh / float(bh))
    return max_rw > 1.30 and max_rh > 1.05


def apply_profile_rules(u, zh, rules):
    """Apply optional profile-driven post-edit rules. Returns (new_zh, matched_bool)."""
    jp = u.get("jp") or ""
    for rule in rules or []:
        if not isinstance(rule, dict):
            continue
        conds = rule.get("jp_contains_all") or []
        if any(c not in jp for c in conds):
            continue
        if rule.get("if_zh_contains") and rule["if_zh_contains"] not in zh:
            continue
        if rule.get("if_zh_endswith") and not zh.endswith(rule["if_zh_endswith"]):
            continue
        new_zh = zh
        for pair in rule.get("zh_replace") or []:
            if isinstance(pair, list) and len(pair) == 2 and pair[0]:
                new_zh = new_zh.replace(str(pair[0]), str(pair[1]))
        suf = rule.get("strip_suffix")
        if suf and new_zh.endswith(suf) and len(new_zh) > len(suf):
            new_zh = new_zh[:-len(suf)]
        if new_zh != zh:
            return new_zh, True
    return zh, False


def post_fix(tr, src, ov, ocr=None, profile_d=None):
    stats = collections.Counter()
    gray_cache = {}
    profile_d = profile_d or {}

    def G(pg):
        if pg not in gray_cache:
            gray_cache[pg] = img_gray(src, pg)
        return gray_cache[pg]

    # 1. Profile-specific deterministic terminology / redundancy rules
    rules = profile_d.get("zh_replace_rules")
    for pg, us in tr.items():
        for u in us:
            if not u.get("ts"):
                continue
            zh = u.get("zh") or ""
            if zh and rules:
                new_zh, hit = apply_profile_rules(u, zh, rules)
                if hit:
                    u["zh"] = new_zh
                    stats["profile_rule_fix"] += 1

    # 2. Within-chapter consistency: identical short JP terms (names / short interjections) share the majority ZH
    buckets = collections.defaultdict(list)
    for pg in sorted(tr.keys()):
        for u in tr[pg]:
            if u.get("ts") and (u.get("zh") or "").strip():
                nj = norm_jp(u.get("jp"))
                if 2 <= len(nj) <= 8 and "。" not in (u.get("jp") or ""):
                    buckets[nj].append(u)
    for nj, us in buckets.items():
        if len(us) < 2:
            continue
        cnt = collections.Counter((u["zh"] or "").replace(" ", "") for u in us)
        if len(cnt) > 1:
            best = cnt.most_common(1)[0][0]
            for u in us:
                if (u["zh"] or "").replace(" ", "") != best and len(u["zh"]) <= 14:
                    u["zh"] = best
                    stats["short_jp_unified"] += 1

    # 3. Geometry / background-polarity guards
    for pg, us in tr.items():
        for u in us:
            if not u.get("ts"):
                continue
            box = u["box"]
            w, h = max(1, box[2] - box[0]), max(1, box[3] - box[1])
            g = G(pg)
            bmed = box_med(g, box)

            page_ocr = (ocr or {}).get(pg, []) if ocr else []
            osc = ocr_score_of(u, page_ocr)
            if is_stylized_outline_sfx(g, box, osc, u):
                u["ts"] = False
                u["zh"] = ""
                u["horizontal"] = False
                u["_stylized_sfx_skip"] = True
                stats["stylized_outline_sfx_skip"] += 1
                continue

            # Color-background title guard: never Telea-flat-fill colored covers
            if u.get("is_title"):
                u["mode_hint"] = "lama_wide" if bmed < 222 else "black_text"
                if h >= 110 and len(u.get("zh") or "") <= 20:
                    u["h_target"] = max(int(u.get("h_target") or 44), min(76, int(h * 0.38)))
                    stats["title_size_floor"] += 1

            # Polarity guard A: white text on black panel mislabeled as dark bubble/float_black
            if not u.get("white_text") and not u.get("is_title"):
                x1b, y1b, x2b, y2b = [int(round(v)) for v in box]
                sub_g = g[max(0, y1b):min(g.shape[0], y2b), max(0, x1b):min(g.shape[1], x2b)]
                if sub_g.size:
                    dark_frac = float((sub_g < 50).mean())
                    bright_frac = float((sub_g > 180).mean())
                    if bmed < 70 and dark_frac >= 0.65 and bright_frac >= 0.012:
                        u["white_text"] = True
                        u["stroke_white"] = False
                        u["mode_hint"] = "lama_wide"
                        stats["black_panel_white_fix"] += 1

            # Polarity guard B: white text claimed inside pure white bubble / light art
            if u.get("white_text") and not u.get("is_title"):
                x1b, y1b, x2b, y2b = [int(round(v)) for v in box]
                sub_g = g[max(0, y1b):min(g.shape[0], y2b), max(0, x1b):min(g.shape[1], x2b)]
                if sub_g.size:
                    bright235 = float((sub_g > 235).mean())
                    dark130 = float((sub_g < 130).mean())
                    if u.get("kind") == "bubble" and bmed >= 234 and bright235 >= 0.60 and dark130 < 0.28:
                        u["white_text"] = False
                        u["stroke_white"] = False
                        u["mode_hint"] = "black_text"
                        stats["white_bubble_black_fix"] += 1
                    elif u.get("kind") == "free" and bmed >= 205 and bright235 >= 0.55 and dark130 >= 0.035:
                        u["white_text"] = False
                        u["stroke_white"] = False
                        u["mode_hint"] = "halo_dark"
                        stats["light_free_white_fix"] += 1

            # White text mode consistency (never pair with halo_dark / black_text / auto)
            if u.get("white_text"):
                rm = ring_med(g, box)
                want_mode = "white_text" if (u["kind"] == "bubble" and rm < 150) else "lama_wide"
                if u.get("mode_hint") != want_mode:
                    u["mode_hint"] = want_mode
                    stats["white_mode_guard"] += 1
                if u.get("stroke_white"):
                    u["stroke_white"] = False
                    stats["white_stroke_clean"] += 1

            # Wide horizontal name/role labels on white background -> horizontal layout
            if (not u.get("is_title") and not u.get("white_text") and not u.get("horizontal")
                    and w > h * 1.6 and h <= 180 and bmed >= 228):
                zh = (u.get("zh") or "").strip()
                ht = min(34, max(22, int(h * 0.30)))
                u["horizontal"] = True
                u["h_target"] = ht
                u["mode_hint"] = "black_text"
                parts = [p for p in re.split(r"\s+", zh) if p]
                if 2 <= len(parts) <= 3 and len("".join(parts)) == len(re.sub(r"\s+", "", zh)):
                    ov[u["uid"]] = [ht, parts]
                stats["wide_label_h"] += 1

            # Footer watermark / page-number protection (preserve scanlation domain footers, exclude 第N話 / END)
            jp_raw = u.get("jp") or ""
            jp_nfkc = unicodedata.normalize("NFKC", jp_raw)
            jp_low = jp_nfkc.lower()
            is_ch_end = bool(re.search(r"(第\s*\d+\s*話|/\s*END)", jp_nfkc, re.I))
            g_h = g.shape[0]
            is_footer_cand = (box[1] > g_h - 120 and h <= 90 and not is_ch_end)
            has_wm_jp = bool(WATERMARK_LITERAL_RE.search(jp_low))
            latin_cnt = len(re.findall(r"[A-Za-z]", jp_nfkc))
            footer_overlap_wm = False
            if is_footer_cand and not has_wm_jp and latin_cnt < 4:
                uw = (box[2] - box[0]) * (box[3] - box[1])
                for ob in page_ocr:
                    obx = ob.get("box")
                    if not obx:
                        continue
                    obt_l = unicodedata.normalize("NFKC", str(ob.get("text") or "")).lower()
                    if not WATERMARK_DOMAIN_RE.search(obt_l):
                        continue
                    ov_a = max(0, min(box[2], obx[2]) - max(box[0], obx[0])) * max(0, min(box[3], obx[3]) - max(box[1], obx[1]))
                    if ov_a >= 0.5 * max(1, uw):
                        footer_overlap_wm = True
                        break
            is_footer_band = is_footer_cand and (has_wm_jp or latin_cnt >= 4 or footer_overlap_wm)
            if (is_footer_band or has_wm_jp) and not u.get("is_title"):
                u["ts"] = False
                u["zh"] = ""
                u["horizontal"] = False
                stats["footer_watermark_skip"] += 1
                continue

            # Large horizontal white banner (e.g. time skips) font-size target from box height
            if u.get("horizontal") and not u.get("is_title") and h >= 90 and u.get("kind") != "bubble":
                want_ht = min(110, max(40, int(h * 0.42)))
                if int(u.get("h_target") or 0) < want_ht:
                    u["h_target"] = want_ht
                    stats["banner_h_target"] += 1

            # Ultra-wide flat free SFX box -> single horizontal line to avoid vertical overflow
            if (u["kind"] == "free" and w > h * 2.2 and h < 45
                    and not u.get("white_text") and not u.get("horizontal") and not u.get("is_title")):
                zh = (u.get("zh") or "").strip()
                ht = min(20, max(14, int(h * 0.6)))
                u["horizontal"] = True
                u["h_target"] = ht
                if bmed >= 228:
                    u["mode_hint"] = "black_text"
                if zh and len(zh) <= 10:
                    ov[u["uid"]] = [ht, [zh]]
                stats["wide_sfx_h"] += 1

    return dict(stats)


def run_chapter(ch, src, work_root, profile, out_dir=None, extras_dir=None,
                default_title="本篇", title=None, translator_mode="vision_api",
                local_finish_only=False, reclean_all=False, redo=False, skip_qa_ocr=False,
                on_progress=None):
    """Run one chapter with local QA self-repair. Returns (exit_code, result_dict) and never calls sys.exit."""
    t_all = time.time()
    work_root = Path(work_root)
    src = Path(src)
    work_root.mkdir(parents=True, exist_ok=True)
    result_fp = work_root / "chapter_result.json"
    ch_label = str(ch)
    profile_d = bootstrap.load_profile(profile)
    profile_path = profile if isinstance(profile, str) else str(work_root / "profile_snapshot.json")
    if isinstance(profile, dict):
        write_json(profile_path, profile)

    log_path_prefix = f"ch {ch_label}"

    def report(stage):
        if on_progress:
            try:
                on_progress(stage)
            except Exception:
                pass

    def fail(code, stage, err, extra=None):
        d = dict(ch=ch_label, status="failed", stage=stage, error=str(err)[:1000], ts=time.time())
        if extra:
            d.update(extra)
        write_json(result_fp, d)
        log(f"WORKER FAILED stage={stage}: {err}")
        return code, d

    try:
        failed_pages = []
        tr_stats = {}
        if not local_finish_only:
            if translator_mode not in ("manual", "machine"):
                cfg_now = bootstrap.load_config()
                missing = [k for k in ("api_key", "base_url", "model") if not str(cfg_now.get(k) or "").strip()]
                if missing:
                    return fail(11, "config", "API 接口尚未接入，config.json 缺少：" + ", ".join(missing) +
                                "。请在 config.json 或审校台「术语与设置」中填入兼容 OpenAI /chat/completions 的接口地址、模型名与 API Key（或使用 --translator manual）。")
            report("prepare")
            log(f"=== prepare ch {log_path_prefix} ===")
            prep = pipeline.run_prepare(str(work_root), str(src), profile_path, ch_label, redo=redo)
            log(f"prepare done: {prep}")

            report("translate")
            log(f"=== translate ({translator_mode}) ===")
            if translator_mode != "manual":
                try:
                    tr_mod.translate_work_root(str(work_root), profile_path, mode=translator_mode)
                except Exception as e:
                    traceback.print_exc()
                    return fail(11, "translate", f"{type(e).__name__}: {e}")

                def api_failed_pages():
                    st_p = work_root / "translate_stats.json"
                    st = json.loads(st_p.read_text(encoding="utf-8")) if st_p.exists() else {}
                    pages = set()
                    for w in st.get("warnings", []):
                        m = re.match(r"^P(\d+): API translation failed", str(w))
                        if m:
                            pages.add(m.group(1).zfill(2))
                    return sorted(pages), st

                failed_pages, tr_stats = api_failed_pages()
                retry_round = 0
                while failed_pages and retry_round < 2:
                    retry_round += 1
                    log(f"retrying API-failed pages round {retry_round}: {failed_pages}")
                    try:
                        tr_mod.translate_work_root(str(work_root), profile_path, mode=translator_mode)
                    except Exception as e:
                        log(f"translate retry exception: {e}")
                    failed_pages, tr_stats = api_failed_pages()

                if failed_pages:
                    return fail(11, "translate_api_pages", f"pages still failing after retries: {failed_pages}")
            else:
                log("translator=manual: skipping API translation, keeping draft/empty translations for review.")
        else:
            st_p = work_root / "translate_stats.json"
            tr_stats = json.loads(st_p.read_text(encoding="utf-8")) if st_p.exists() else {}
            log("local-finish-only mode: skipped prepare and translation API")

        # Deterministic post-fixes
        report("post_fix")
        tr_p = work_root / "translations.json"
        if not (work_root / "translations_model_raw.json").exists():
            write_json(work_root / "translations_model_raw.json", json.loads(tr_p.read_text(encoding="utf-8")))
        tr = json.loads(tr_p.read_text(encoding="utf-8"))
        ov_path = work_root / "manual_overrides.json"
        manual_ov = json.loads(ov_path.read_text(encoding="utf-8")) if ov_path.exists() else {}
        ocr_d = json.loads((work_root / "ocr.json").read_text(encoding="utf-8")) if (work_root / "ocr.json").exists() else {}

        s1 = post_fix(tr, src, manual_ov, ocr_d, profile_d=profile_d)
        rec_notes = tr_mod.reconcile_ocr_ownership(tr, ocr_d)
        s2 = post_fix(tr, src, manual_ov, ocr_d, profile_d=profile_d)
        pf_stats = dict(collections.Counter(s1) + collections.Counter(s2))
        if rec_notes:
            pf_stats["ocr_reconciled"] = len(rec_notes)
        write_json(tr_p, tr)
        write_json(ov_path, manual_ov)
        log(f"post_fix stats: {pf_stats}")
        if reclean_all:
            log("=== reclean-all: full page clean with smart mask engine ===")
            pipeline.clean_pages(str(work_root), str(src), pages=None)

        meta = json.loads((work_root / "meta.json").read_text(encoding="utf-8")) if (work_root / "meta.json").exists() else {}
        resolved_title = (title or meta.get("title") or tr_stats.get("title") or "").strip() or default_title
        resolved_title = re.sub(r"^第\s*\d+(?:\.\d+)?\s*话\s*", "", resolved_title).strip() or default_title
        log(f"chapter title resolved: {resolved_title!r}")

        manual_cols_ov = {k: list(v) for k, v in manual_ov.items()}

        def load_merged_overrides():
            merged = {}
            auto_ov_p = work_root / "auto_overrides.json"
            if auto_ov_p.exists():
                try:
                    merged.update(json.loads(auto_ov_p.read_text(encoding="utf-8")))
                except Exception:
                    pass
            merged.update(manual_cols_ov)
            return merged

        def do_finish():
            ov_use = load_merged_overrides()
            write_json(ov_path, ov_use)
            return pipeline.run_finish(
                str(work_root), str(src), profile_path, ch_label,
                title=resolved_title, redo_clean=False,
                out_dir=out_dir, extras_dir=extras_dir,
                overrides=str(ov_path), skip_qa_ocr=skip_qa_ocr,
            )

        seen_sigs = set()
        title_prefix_fixed = set()
        repair_rounds_done = 0
        fin = None
        for attempt in range(3):
            report(f"finish_attempt_{attempt + 1}")
            log(f"=== run_finish attempt {attempt + 1} ===")
            try:
                fin = do_finish()
            except Exception as e:
                traceback.print_exc()
                return fail(21, "finish_exception", f"{type(e).__name__}: {e}")

            qr = json.loads((work_root / "qa_result.json").read_text(encoding="utf-8"))
            lm = json.loads((work_root / "layout_metrics.json").read_text(encoding="utf-8"))
            errs = qr.get("errors", [])
            failures = lm.get("failures", [])
            if not errs and not failures:
                log(f"QA clean on attempt {attempt + 1}!")
                break

            sig = json.dumps([errs, failures], ensure_ascii=False, sort_keys=True)
            if sig in seen_sigs:
                log("QA errors unchanged from previous repair pass; stop retrying.")
                break
            seen_sigs.add(sig)
            if attempt >= 2:
                break
            repair_rounds_done += 1

            tr = json.loads(tr_p.read_text(encoding="utf-8"))
            by_uid = {u["uid"]: (pg, u) for pg, us in tr.items() for u in us}
            reclean = set()
            touched = 0

            for f in failures:
                if isinstance(f, list) and f and f[0] in by_uid:
                    uid = f[0]
                    _, u = by_uid[uid]
                    u["target"] = max(14, int((u.get("target") or 26) * 0.85))
                    if uid in manual_cols_ov and manual_cols_ov[uid]:
                        manual_cols_ov[uid][0] = max(12, int((manual_cols_ov[uid][0] or u["target"]) * 0.88))
                    touched += 1

            for e in errs:
                # Page-level (no-uid) QA error: title block lacks chapter number -> prepend deterministic chapter prefix
                if "title blocks missing chapter number" in e:
                    m_pg = re.search(r"P(\d+)", e)
                    target_pgs = [k for k in tr.keys() if m_pg and int(k) == int(m_pg.group(1))] if m_pg else []
                    ch_num = ch_label if re.fullmatch(r"\d+(?:\.\d+)?", ch_label) else None
                    for pg_k in target_pgs:
                        if ch_num and pg_k not in title_prefix_fixed:
                            fixed_here = False
                            for tu in tr.get(pg_k, []):
                                if tu.get("ts") and tu.get("is_title") and not re.search(r"(第\d+(?:\.\d+)?话|最终话)", tu.get("zh") or ""):
                                    base_zh = (tu.get("zh") or "").strip()
                                    tu["zh"] = (f"第{ch_num}话 " + base_zh) if base_zh else (f"第{ch_num}话 {resolved_title}")
                                    manual_cols_ov.pop(tu["uid"], None)
                                    touched += 1
                                    fixed_here = True
                                    log(f"QA title fix: {tu['uid']} 标题缺少章节号 -> {tu['zh']!r}")
                                    break
                            if fixed_here:
                                title_prefix_fixed.add(pg_k)
                    continue

                m_uid = re.search(r"(\d+_u\d+)", e)
                if not m_uid:
                    continue
                uid = m_uid.group(1)
                if uid not in by_uid:
                    continue
                pg, u = by_uid[uid]
                osc_u = ocr_score_of(u, ocr_d.get(pg, []))
                nj_len = len(norm_jp(u.get("jp") or ""))
                is_dubious_sfx = (osc_u < 0.44 and nj_len <= 4 and u.get("kind") in ("bubble", "free"))
                if is_dubious_sfx and attempt >= 1 and any(k in e for k in ("residual Japanese", "center drift", "no_fit", "exceeds its region", "ink overlap")):
                    u["ts"] = False
                    u["zh"] = ""
                    u["horizontal"] = False
                    u["_qa_fallback_keep_original"] = True
                    reclean.add(pg)
                    touched += 1
                    log(f"QA fallback: {uid} low-confidence short SFX(ocr={osc_u:.2f}) still failing -> keep original & reclean P{pg}")
                    continue
                if "residual Japanese" in e:
                    if u.get("white_text"):
                        x1b, y1b, x2b, y2b = [int(round(v)) for v in u["box"]]
                        gg = img_gray(src, pg)
                        sg = gg[max(0, y1b):min(gg.shape[0], y2b), max(0, x1b):min(gg.shape[1], x2b)]
                        d130 = float((sg < 130).mean()) if sg.size else 0.0
                        if d130 >= 0.03 or attempt >= 1:
                            u["white_text"] = False
                            u["stroke_white"] = bool(u.get("kind") == "free")
                            u["mode_hint"] = "lama_wide"
                            log(f"QA polarity flip: {uid} white_text=True still residual (dark130={d130:.3f}) -> dark text lama_wide")
                        else:
                            u["mode_hint"] = "lama_wide"
                    else:
                        u["mode_hint"] = "lama_wide"
                        if u.get("kind") != "bubble" and ring_med(img_gray(src, pg), u["box"]) < 215:
                            u["white_text"] = True
                            u["stroke_white"] = False
                    reclean.add(pg)
                    touched += 1
                elif "black-text ink sits on dark pixels" in e:
                    u["white_text"] = True
                    u["stroke_white"] = False
                    u["mode_hint"] = "lama_wide"
                    reclean.add(pg)
                    touched += 1
                elif any(k in e for k in ("exceeds its region", "center drift", "ink overlap", "no_fit")):
                    base_t = u.get("target") or u.get("h_target") or 26
                    new_t = max(11, int(base_t * 0.85))
                    u["target"] = new_t
                    if u.get("h_target") is not None:
                        u["h_target"] = min(int(u["h_target"]), max(11, int(u["h_target"] * 0.85)))
                    manual_cols_ov[uid] = [new_t]
                    if "no_fit" in e and u.get("zh", "").endswith("……"):
                        u["zh"] = u["zh"][:-2]
                        manual_cols_ov.pop(uid, None)
                        u["target"] = max(14, min(u["target"], 26))
                        u["h_target"] = u["target"] if u.get("h_target") is not None else None
                    touched += 1
                elif any(k in e for k in ("rendered text", "ts=True unit missing from output blocks", "chapter number broken in title")):
                    # Stale explicit column overrides (ov[1]) override zh at render time and can split 第N话 across columns.
                    if uid in manual_cols_ov:
                        manual_cols_ov.pop(uid, None)
                        touched += 1
                        log(f"QA override clear: {uid} 清除过期固定列覆盖 ({e.split(':')[0]})")

            log(f"local QA repair round {repair_rounds_done}: touched={touched}, reclean_pages={sorted(reclean)}")
            write_json(tr_p, tr)
            write_json(ov_path, manual_ov)
            if reclean:
                pipeline.clean_pages(str(work_root), str(src), pages=reclean)
            if touched == 0:
                log("no actionable uid-level repair found; stop outer repair loop.")
                break

        report("verifying")
        tr = json.loads(tr_p.read_text(encoding="utf-8"))
        qr = json.loads((work_root / "qa_result.json").read_text(encoding="utf-8"))
        lm = json.loads((work_root / "layout_metrics.json").read_text(encoding="utf-8"))
        expected_pages = len(tr)
        tr_imgs = list((work_root / "translated").glob("*.png")) if (work_root / "translated").exists() else []
        pages_ok = len(tr_imgs) == expected_pages and expected_pages >= 1
        pdf_path = Path(fin["pdf"]) if fin else None
        pdf_ok = bool(pdf_path and pdf_path.exists() and pdf_path.stat().st_size > 50000)
        qa_errors = len(qr.get("errors", []))
        qa_warnings = len(qr.get("warnings", []))
        failures = lm.get("failures", [])

        status = "ok"
        exit_code = 0
        if not pages_ok or not pdf_ok:
            status = "incomplete_output"
            exit_code = 20
        elif qa_errors > 0 or failures:
            status = "qa_issues"
            exit_code = 20

        out = dict(
            ts=time.time(), ch=ch_label, status=status, pages=expected_pages, translated_pngs=len(tr_imgs),
            title=resolved_title, pdf=str(pdf_path) if pdf_path else None,
            pdf_bytes=(pdf_path.stat().st_size if pdf_path and pdf_path.exists() else 0),
            qa_errors=qa_errors, qa_warnings=qa_warnings, layout_failures=failures,
            qa_error_sample=qr.get("errors", [])[:20], qa_warning_sample=qr.get("warnings", [])[:20],
            api_failed_pages=failed_pages, post_fix_stats=pf_stats, repair_rounds=repair_rounds_done,
            api_usage=tr_stats.get("usage"), model_title=tr_stats.get("title"),
            transcript=fin.get("transcript") if fin else None,
            overview=fin.get("overview") if fin else None,
            total_worker_s=round(time.time() - t_all, 1),
        )
        write_json(result_fp, out)
        log(f"WORKER DONE status={status} pages={expected_pages} qa={qa_errors}/{qa_warnings} total_s={out['total_worker_s']}")
        return exit_code, out
    except Exception as e:
        traceback.print_exc()
        return fail(22, "unexpected", f"{type(e).__name__}: {e}")


def main():
    ap = argparse.ArgumentParser(prog="chapter_worker")
    ap.add_argument("--ch", required=True)
    ap.add_argument("--src", required=True)
    ap.add_argument("--work-root", required=True)
    ap.add_argument("--profile", required=True)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--extras-dir", default=None)
    ap.add_argument("--default-title", default="本篇")
    ap.add_argument("--title", default=None)
    ap.add_argument("--translator", default="vision_api", choices=["vision_api", "text_api", "manual", "machine"])
    ap.add_argument("--local-finish-only", action="store_true")
    ap.add_argument("--reclean-all", action="store_true")
    ap.add_argument("--redo", action="store_true")
    ap.add_argument("--skip-qa-ocr", action="store_true")
    args = ap.parse_args()

    cfg = bootstrap.load_config()
    out_dir = args.out_dir or bootstrap.resolve_root_path(cfg.get("out_dir", "output/pdf"))
    extras_dir = args.extras_dir or bootstrap.resolve_root_path(cfg.get("extras_dir", "output"))
    code, _ = run_chapter(
        ch=args.ch, src=args.src, work_root=args.work_root, profile=args.profile,
        out_dir=out_dir, extras_dir=extras_dir, default_title=args.default_title, title=args.title,
        translator_mode=args.translator, local_finish_only=args.local_finish_only,
        reclean_all=args.reclean_all, redo=args.redo, skip_qa_ocr=args.skip_qa_ocr,
    )
    sys.exit(code)


if __name__ == "__main__":
    main()
