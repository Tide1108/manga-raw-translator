# -*- coding: utf-8 -*-
"""Unified CLI for manga-toolkit (local images / zip in -> translated PDF out; no built-in scraping).

Examples (run from toolkit root):
  python -m src.asset_fetch                          # download OCR / detector / LaMa models once
  python -m src.cli selfcheck                        # environment + local model check (offline)
  python -m src.cli auto --work example --ch 1 --src D:/raw/ch01 --title 标题
  python -m src.cli batch --work example --src-root D:/raw_series --only 1,2,3
  python -m src.cli review --port 8765
"""
import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import bootstrap  # noqa: E402
import pipeline  # noqa: E402
from local_source import ch_dir_key, ensure_local_chapter  # noqa: E402


def load_profile_path(args):
    if getattr(args, 'profile', None):
        p = os.path.abspath(args.profile)
    else:
        work = getattr(args, 'work', None) or 'example'
        p = os.path.join(bootstrap.ROOT, 'profiles', f'{work}.json')
    if not os.path.isfile(p):
        raise FileNotFoundError(f'找不到作品配置：{p}（可在 profiles/ 下新建作品 JSON，或用 --profile 指定）')
    return p


def resolve_dirs(args, profile_path):
    cfg = bootstrap.load_config()
    ch_label = str(args.ch).strip()
    key = ch_dir_key(ch_label)
    work = getattr(args, 'work', None) or os.path.splitext(os.path.basename(profile_path))[0]
    work_root = getattr(args, 'work_root', None) or os.path.join(
        bootstrap.resolve_root_path(cfg.get('runs_dir', 'runs')), work, f'ch{key}')
    out_dir = getattr(args, 'out_dir', None) or bootstrap.resolve_root_path(cfg.get('out_dir', 'output/pdf'))
    extras_dir = getattr(args, 'extras_dir', None) or bootstrap.resolve_root_path(cfg.get('extras_dir', 'output'))
    return ch_label, work_root, out_dir, extras_dir


def run_auto(args):
    import chapter_worker
    profile_path = load_profile_path(args)
    work = getattr(args, 'work', None) or os.path.splitext(os.path.basename(profile_path))[0]
    src = ensure_local_chapter(work, str(args.ch).strip(), src_arg=getattr(args, 'src', None), auto_slice=not getattr(args, 'no_slice', False))
    ch_label, work_root, out_dir, extras_dir = resolve_dirs(args, profile_path)
    code, res = chapter_worker.run_chapter(
        ch=ch_label, src=src, work_root=work_root, profile=profile_path,
        out_dir=out_dir, extras_dir=extras_dir,
        default_title=args.default_title, title=args.title,
        translator_mode=args.translator, local_finish_only=args.local_finish_only,
        reclean_all=args.reclean_all, redo=args.redo, skip_qa_ocr=args.skip_qa_ocr,
    )
    print('\n================ 全流程汇总 ================')
    print(f'状态: {res.get("status")} | 页数: {res.get("pages")} | 标题: {res.get("title")}')
    print(f'PDF: {res.get("pdf")}')
    print(f'QA: errors={res.get("qa_errors")}, warnings={res.get("qa_warnings")}, 自修轮数={res.get("repair_rounds")}')
    return code


def selfcheck(with_api=False):
    import torch, cv2, onnxruntime, transformers
    print('torch:', torch.__version__, 'cuda:', torch.cuda.is_available())
    print('transformers:', transformers.__version__, 'onnxruntime:', onnxruntime.__version__, 'cv2:', cv2.__version__)
    missing = []
    for name, p in [
        ('detector.onnx', bootstrap.DETECTOR_PATH),
        ('big-lama.pt', bootstrap.LAMA_PATH),
        ('manga-ocr/config.json', os.path.join(bootstrap.MOCR_DIR, 'config.json')),
        ('manga-ocr/pytorch_model.bin', os.path.join(bootstrap.MOCR_DIR, 'pytorch_model.bin')),
    ]:
        if not os.path.exists(p):
            missing.append(name)
        else:
            print(f'[OK] 模型存在: {name} ({round(os.path.getsize(p) / 1048576, 1)} MB)')
    if missing:
        raise RuntimeError(f'缺少模型文件：{missing}\n请先运行：python -m src.asset_fetch')

    from ocr_stage import get_mocr
    get_mocr()
    print('[OK] manga-ocr 本地加载成功')
    from run_clean import get_lama
    get_lama(bootstrap.LAMA_PATH)
    print('[OK] LaMa 本地模型加载成功')

    profs = sorted(f for f in os.listdir(os.path.join(bootstrap.ROOT, 'profiles')) if f.endswith('.json')) \
        if os.path.isdir(os.path.join(bootstrap.ROOT, 'profiles')) else []
    checked_fonts = set()
    for fn in profs:
        prof = json.load(open(os.path.join(bootstrap.ROOT, 'profiles', fn), encoding='utf-8'))
        for fk in ('body_font', 'title_font'):
            if prof.get(fk):
                fp = bootstrap.resolve_root_path(prof[fk])
                if not os.path.exists(fp) or fp in checked_fonts:
                    raise RuntimeError(f'缺少字体：{fp}（配置 {fn} 的 {fk}）')
                checked_fonts.add(fp)
    print(f'[OK] 字体齐全（已核对 {len(checked_fonts)} 个字体文件）')

    cfg = bootstrap.load_config()
    if with_api:
        if not cfg.get('api_key'):
            raise RuntimeError('未配置 config.json 的 api_key，无法做 API 连通测试')
        import translator as tr_mod
        txt, usage = tr_mod.call_chat(cfg, [{'role': 'user', 'content': '只回复两个字：正常'}], json_mode=False, max_tokens=100)
        print('[OK] API 连通测试返回：', txt, 'usage:', usage)
    else:
        print(f'[INFO] 当前 API model={cfg.get("model")}, api_key={"已配置" if cfg.get("api_key") else "未配置"}（加 --api 可测连通）')
    print('SELF-CHECK PASSED')


def main():
    ap = argparse.ArgumentParser(prog='manga-toolkit')
    sub = ap.add_subparsers(dest='cmd', required=True)

    def add_common(p):
        p.add_argument('--work', default='example', help='profiles/ 下作品 key（默认 example）')
        p.add_argument('--profile', default=None, help='直接指定作品 profile JSON 路径')
        p.add_argument('--ch', required=True, help='话数标签，支持小数如 1、12、15.5')

    p_auto = sub.add_parser('auto', help='本地单话一键全流程（带极性护栏、断点缓存与 QA 自修）')
    add_common(p_auto)
    p_auto.add_argument('--src', default=None, help='本地生肉目录或 zip/cbz（不给则找 sources/<work>/ch<N>）')
    p_auto.add_argument('--work-root', default=None)
    p_auto.add_argument('--out-dir', default=None)
    p_auto.add_argument('--extras-dir', default=None)
    p_auto.add_argument('--translator', default='vision_api', choices=['vision_api', 'text_api', 'manual', 'machine'])
    p_auto.add_argument('--title', default=None, help='指定本话中文标题（覆盖自动解析）')
    p_auto.add_argument('--default-title', default='本篇')
    p_auto.add_argument('--redo', action='store_true', help='重做检测与 OCR')
    p_auto.add_argument('--local-finish-only', action='store_true', help='跳过检测/OCR/API，仅对已有译文重跑护栏与后段')
    p_auto.add_argument('--reclean-all', action='store_true', help='强制全页重新擦字（仍跳过 API）')
    p_auto.add_argument('--skip-qa-ocr', action='store_true')
    p_auto.add_argument('--no-slice', action='store_true', help='关闭长条自动切图（默认自动识别长条并切分）')

    p_batch = sub.add_parser('batch', help='多话顺序长程批处理（本地源、断点续跑、熔断停机）')
    p_batch.add_argument('--work', required=True)
    p_batch.add_argument('--profile', default=None)
    p_batch.add_argument('--src-root', default=None, help='本地原图根目录（子目录 ch1, ch2... 或 ch1.zip）')
    p_batch.add_argument('--out-dir', default=None)
    p_batch.add_argument('--extras-dir', default=None)
    p_batch.add_argument('--only', default=None, help='只跑指定话号，逗号分隔')
    p_batch.add_argument('--start-from', default=None)
    p_batch.add_argument('--timeout-s', type=int, default=2400)
    p_batch.add_argument('--max-attempts', type=int, default=2)
    p_batch.add_argument('--continue-on-qa-error', action='store_true')
    p_batch.add_argument('--translator', default='vision_api', choices=['vision_api', 'text_api', 'manual', 'machine'])
    p_batch.add_argument('--default-title', default='本篇')

    p_prep = sub.add_parser('prepare', help='只对本地源跑检测+OCR+分组')
    add_common(p_prep)
    p_prep.add_argument('--src', default=None)
    p_prep.add_argument('--work-root', default=None)
    p_prep.add_argument('--redo', action='store_true')
    p_prep.add_argument('--no-slice', action='store_true')

    p_tr = sub.add_parser('translate', help='对已 prepare 的运行目录做 API 翻译')
    p_tr.add_argument('--work-root', required=True)
    p_tr.add_argument('--profile', default=None)
    p_tr.add_argument('--work', default='example')
    p_tr.add_argument('--mode', default='vision_api', choices=['vision_api', 'text_api'])

    p_fin = sub.add_parser('finish', help='对已翻译目录跑后段出 PDF（尊重人工译文/样式）')
    add_common(p_fin)
    p_fin.add_argument('--src', default=None)
    p_fin.add_argument('--work-root', default=None)
    p_fin.add_argument('--out-dir', default=None)
    p_fin.add_argument('--extras-dir', default=None)
    p_fin.add_argument('--title', default=None)
    p_fin.add_argument('--redo-clean', action='store_true')
    p_fin.add_argument('--skip-qa-ocr', action='store_true')

    p_rev = sub.add_parser('review', help='启动本地审校网页（http://127.0.0.1:8765）')
    p_rev.add_argument('--port', type=int, default=8765)

    p_chk = sub.add_parser('selfcheck', help='环境与本地模型自检（默认不联网）')
    p_chk.add_argument('--api', action='store_true', help='额外调用一次真实 LLM API 测试连通（消耗极少 token）')

    p_fm = sub.add_parser('fetch-models', help='下载/校验检测器、LaMa 与 manga-ocr 模型')
    p_fm.add_argument('--check', action='store_true', help='只检查不下载')
    p_fm.add_argument('--only', default=None, help='逗号分隔子集：detector,lama,ocr,fonts')
    p_fm.add_argument('--proxy', default=None)
    p_fm.add_argument('--hf-endpoint', default=None, help='HF 镜像地址，如 https://hf-mirror.com')

    args = ap.parse_args()

    if args.cmd == 'auto':
        sys.exit(run_auto(args))
    elif args.cmd == 'batch':
        import batch as batch_mod
        code = 0
        st = batch_mod.run_batch(
            work=args.work, profile_path=args.profile, src_root=args.src_root,
            out_dir=args.out_dir, extras_dir=args.extras_dir,
            only=args.only.split(',') if args.only else None, start_from=args.start_from,
            timeout_s=args.timeout_s, max_attempts=args.max_attempts,
            halt_on_qa_error=not args.continue_on_qa_error,
            translator_mode=args.translator, default_title=args.default_title,
        )
        code = 0 if st.get('status') == 'completed_all' else (3 if '原图' in (st.get('halt_reason') or '') else 4)
        sys.exit(code)
    elif args.cmd == 'prepare':
        profile_path = load_profile_path(args)
        work = os.path.splitext(os.path.basename(profile_path))[0]
        src = ensure_local_chapter(work, str(args.ch).strip(), src_arg=args.src, auto_slice=not getattr(args, 'no_slice', False))
        _, work_root, _, _ = resolve_dirs(args, profile_path)
        run_prepare_res = pipeline.run_prepare(work_root, src, profile_path, str(args.ch).strip(), redo=args.redo)
        print(run_prepare_res)
    elif args.cmd == 'translate':
        import translator as tr_mod
        prof_p = args.profile or os.path.join(bootstrap.ROOT, 'profiles', f'{args.work}.json')
        tr_mod.translate_work_root(args.work_root, prof_p, mode=args.mode)
    elif args.cmd == 'finish':
        profile_path = load_profile_path(args)
        work = os.path.splitext(os.path.basename(profile_path))[0]
        ch_label, work_root, out_dir, extras_dir = resolve_dirs(args, profile_path)
        src = ensure_local_chapter(work, ch_label, src_arg=args.src)
        pipeline.run_finish(work_root, src, profile_path, ch_label, title=args.title,
                            redo_clean=args.redo_clean, out_dir=out_dir, extras_dir=extras_dir,
                            skip_qa_ocr=args.skip_qa_ocr)
    elif args.cmd == 'review':
        import review_server
        review_server.main(port=args.port)
    elif args.cmd == 'selfcheck':
        selfcheck(with_api=args.api)
    elif args.cmd == 'fetch-models':
        import asset_fetch
        only = args.only.split(',') if args.only else None
        res = asset_fetch.ensure_assets(only=only, proxy=args.proxy, hf_endpoint=args.hf_endpoint, check_only=args.check)
        sys.exit(0 if res.get('ok') else 1)


if __name__ == '__main__':
    main()
