import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
# -*- coding: utf-8 -*-
"""本地漫画汉化审校网页后端（FastAPI + uvicorn，仅监听 127.0.0.1）。

只依赖同目录流水线模块（pipeline / translator / chapter_worker / local_source），均在用到时延迟导入。
"""
import argparse
import contextlib
import copy
import io
import json
import re
import threading
import time
import traceback
import urllib.parse
import uuid
import webbrowser

import uvicorn
from fastapi import Body, FastAPI, HTTPException, Query
from fastapi.responses import FileResponse

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(SRC_DIR, '..'))
if ROOT not in sys.path:
    sys.path.insert(1, ROOT)

STATIC_HTML = os.path.join(SRC_DIR, 'static', 'index.html')
CONFIG_PATH = os.path.join(ROOT, 'config.json')
PROFILES_DIR = os.path.join(ROOT, 'profiles')

IMG_EXTS = ('.png', '.jpg', '.jpeg', '.webp')
EDITABLE_FIELDS = (
    'zh', 'ts', 'jp', 'white_text', 'stroke_white', 'horizontal',
    'is_title', 'mode_hint', 'h_target',
)
BOOL_FIELDS = ('ts', 'white_text', 'stroke_white', 'horizontal', 'is_title')

app = FastAPI(title='漫画生肉翻译 - 本地审校')

JOBS = {}
JOBS_LOCK = threading.Lock()
PIPELINE_LOCK = threading.Lock()
MAX_LOG_LINES = 3000


# ---------------- 基础工具 ----------------

def load_config():
    if os.path.exists(CONFIG_PATH):
        with open(CONFIG_PATH, encoding='utf-8') as f:
            return json.load(f)
    return {}


def save_json(path, data):
    tmp = path + '.tmp_review'
    with open(tmp, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


def cfg_subdir(cfg, key, default):
    p = cfg.get(key) or default
    return p if os.path.isabs(p) else os.path.join(ROOT, p)


def check_key(key, label='key'):
    if not key or not re.fullmatch(r'[A-Za-z0-9_\-]+', str(key)):
        raise HTTPException(400, f'非法的{label}: {key!r}')
    return str(key)


def ensure_under_root(path):
    full = os.path.normpath(os.path.abspath(path))
    try:
        common = os.path.commonpath([os.path.normpath(ROOT), full])
    except ValueError:
        common = ''
    if common != os.path.normpath(ROOT):
        raise HTTPException(403, '路径不在工具包目录内，已拒绝访问')
    return full


def profile_path_for(work):
    work = check_key(work, '作品标识')
    p = os.path.join(PROFILES_DIR, work + '.json')
    if not os.path.isfile(p):
        raise HTTPException(404, f'作品档案不存在: profiles/{work}.json')
    return p


def read_meta(work_root):
    p = os.path.join(work_root, 'meta.json')
    if os.path.isfile(p):
        try:
            with open(p, encoding='utf-8') as f:
                return json.load(f)
        except Exception:
            return {}
    return {}


def list_page_images(d):
    """返回 {页码键: 图片绝对路径}，仅匹配 01.png 这类数字文件名。"""
    out = {}
    if not os.path.isdir(d):
        return out
    for name in sorted(os.listdir(d)):
        stem, ext = os.path.splitext(name)
        if ext.lower() in IMG_EXTS and re.fullmatch(r'\d+', stem):
            out[stem] = os.path.join(d, name)
    return out


def resolve_work_ch_dirs(work, ch):
    """解析生肉目录与运行目录，兼容 ch62 或 ch062 这类目录名。"""
    work = check_key(work, '作品标识')
    try:
        ch_int = int(ch)
    except (TypeError, ValueError):
        raise HTTPException(400, f'非法话数: {ch!r}')
    cfg = load_config()
    src_base = os.path.join(cfg_subdir(cfg, 'sources_dir', 'sources'), work)
    run_base = os.path.join(cfg_subdir(cfg, 'runs_dir', 'runs'), work)

    def resolve(base):
        direct = os.path.join(base, f'ch{ch_int}')
        if os.path.isdir(direct):
            return direct
        if os.path.isdir(base):
            for name in sorted(os.listdir(base)):
                m = re.fullmatch(r'ch0*(\d+)', name)
                if m and int(m.group(1)) == ch_int and os.path.isdir(os.path.join(base, name)):
                    return os.path.join(base, name)
        return direct

    return resolve(src_base), resolve(run_base), ch_int, src_base, run_base


def find_pdf_path(work_root, ch_int, title):
    """尽力找到已导出的成品 PDF 路径。"""
    meta = read_meta(work_root)
    for cand in (meta.get('pdf'), meta.get('last_pdf')):
        if cand and os.path.isfile(cand):
            return cand
    cfg = load_config()
    out_dir = cfg_subdir(cfg, 'out_dir', '成品PDF')
    prof_files = []
    if os.path.isdir(out_dir):
        prof_files = [f for f in os.listdir(out_dir)
                      if f.lower().endswith('.pdf') and f'第{ch_int}话' in f]
        if title:
            exact_like = [f for f in prof_files if f.endswith(f'——{title}.pdf')]
            if exact_like:
                exact_like.sort(key=lambda f: os.path.getmtime(os.path.join(out_dir, f)), reverse=True)
                return os.path.join(out_dir, exact_like[0])
        if prof_files:
            prof_files.sort(key=lambda f: os.path.getmtime(os.path.join(out_dir, f)), reverse=True)
            return os.path.join(out_dir, prof_files[0])
    return ''


def public_profile(key, data):
    return {
        'key': key,
        'name': data.get('name') or key,
        'glossary': data.get('glossary') or {},
        'protected_terms': data.get('protected_terms') or [],
    }


def masked_config(cfg):
    key = cfg.get('api_key') or ''
    mask = (key[:6] + '****') if key else ''
    vision = cfg.get('vision_enabled', True)
    return {
        'api_key': mask,
        'has_api_key': bool(key),
        'model': cfg.get('model') or '',
        'base_url': cfg.get('base_url') or '',
        'proxy': cfg.get('proxy') or '',
        'vision_enabled': bool(vision),
        'translator_default': 'vision_api' if vision else 'text_api',
        'api_timeout_s': cfg.get('api_timeout_s'),
        'api_concurrency': cfg.get('api_concurrency'),
        'out_dir': cfg.get('out_dir') or '成品PDF',
        'sources_dir': cfg.get('sources_dir') or 'sources',
        'runs_dir': cfg.get('runs_dir') or 'runs',
    }


# ---------------- 后台任务 ----------------

class JobLogWriter(io.TextIOBase):
    encoding = 'utf-8'

    def __init__(self, job, orig):
        self.job = job
        self.orig = orig
        self.buf = ''

    def writable(self):
        return True

    def write(self, s):
        if not s:
            return 0
        if self.orig is not None:
            try:
                self.orig.write(s)
                self.orig.flush()
            except Exception:
                pass
        self.buf += s.replace('\r\n', '\n')
        while '\n' in self.buf:
            line, self.buf = self.buf.split('\n', 1)
            self.append_line(line)
        return len(s)

    def append_line(self, line):
        log = self.job['log']
        log.append(line)
        if len(log) > MAX_LOG_LINES:
            del log[:len(log) - (MAX_LOG_LINES - 500)]

    def flush(self):
        if self.buf:
            self.append_line(self.buf)
            self.buf = ''
        if self.orig is not None:
            try:
                self.orig.flush()
            except Exception:
                pass


def push_job_log(job, text):
    for line in str(text).splitlines():
        writer_append = job.get('_writer')
        if writer_append is not None:
            writer_append.append_line(line)
        else:
            job['log'].append(line)


def make_on_progress(job):
    last = {'text': None, 'time': 0.0}

    def on_progress(*args, **kwargs):
        if len(args) == 2 and all(isinstance(a, (int, float)) for a in args):
            text = f'翻译进度: {int(args[0])}/{int(args[1])}'
        elif args:
            text = ' '.join(str(a) for a in args)
        else:
            text = str(kwargs)
        now = time.time()
        if text != last['text'] and (now - last['time'] >= 0.3 or text != last['text']):
            last['text'] = text
            last['time'] = now
            push_job_log(job, text)
            job['stage'] = text[:80]

    return on_progress


def ensure_sources(work, ch_int, src, src_base, job):
    """Local-only source lookup: sources/<work>/ch<N>/ (or .zip/.cbz). Never downloads from network."""
    imgs = list_page_images(src)
    if len(imgs) >= 1:
        push_job_log(job, f'本地页图已存在（{len(imgs)} 张）: {src}')
        return src
    job['stage'] = '准备本地页图'
    import local_source
    try:
        got = local_source.ensure_local_chapter(work, str(ch_int), sources_dir=src_base.rsplit(os.sep + work, 1)[0] if src_base.endswith(os.sep + work) else None)
    except Exception as e:
        raise RuntimeError(
            f'未找到第 {ch_int} 话本地原图（{e}）。'
            f'请先将已切页的日文原图放入 sources/{work}/ch{ch_int}/（或压缩包 sources/{work}/ch{ch_int}.zip）后重试；'
            f'工具箱不会自动从网络下载漫画。'
        )
    push_job_log(job, f'本地源图就绪: {got}（{len(list_page_images(got))} 张）')
    return got


def run_pipeline_action(job, spec):
    import pipeline

    work = spec['work']
    ch = int(spec['ch'])
    action = spec['action']
    user_title = (spec.get('title') or '').strip()
    translator_mode = spec.get('translator') or 'vision_api'
    cfg = load_config()
    src, work_root, ch_int, src_base, _ = resolve_work_ch_dirs(work, ch)
    profile_path = profile_path_for(work)
    os.makedirs(work_root, exist_ok=True)

    if action == 'prepare':
        src = ensure_sources(work, ch_int, src, src_base, job)
        job['stage'] = '前段处理（检测/OCR/分组）'
        push_job_log(job, f'>>> run_prepare(work_root={work_root}, src={src}, ch={ch_int})')
        pipeline.run_prepare(work_root, src, profile_path, ch_int)
        push_job_log(job, '>>> run_prepare 完成')

    if action == 'auto':
        job['stage'] = f'全自动翻译（带极性护栏与 QA 自修，{translator_mode}）'
        import chapter_worker
        cfg = load_config()
        code, res = chapter_worker.run_chapter(
            ch=str(ch_int), src=src, work_root=work_root, profile=profile_path,
            out_dir=cfg_subdir(cfg, 'out_dir', 'output/pdf'),
            extras_dir=cfg_subdir(cfg, 'extras_dir', 'output'),
            default_title='本篇', title=user_title or None,
            translator_mode=translator_mode,
            on_progress=lambda stage: push_job_log(job, f'[stage] {stage}'),
        )
        job['stage'] = '完成' if code == 0 else f'完成但 QA 有残留（错误 {res.get("qa_errors")}，可在审校页改字后导出）'
        job['result'] = make_json_safe(res)
        push_job_log(job, f'>>> chapter_worker 结束: exit={code}, status={res.get("status")}, pdf={res.get("pdf")}')
        if code not in (0, 20):
            raise RuntimeError(f'流水线未完成（exit={code}, stage={res.get("stage")}）：{res.get("error")}')
        return

    if action == 'prepare':
        job['stage'] = '前段完成'
        job['result'] = {'work_root': work_root, 'src': src, 'message': '前段已完成，可进入审校手动翻译后导出。'}
        push_job_log(job, '前段处理完成，可在「审校工作台」加载并编辑译文。')
        return

    if action == 'finish':
        title = user_title or (read_meta(work_root).get('title') or '').strip()
        if not title:
            raise RuntimeError('缺少标题：请先在标题输入框填写标题再导出。')
        if not os.path.isfile(os.path.join(work_root, 'translations.json')):
            raise RuntimeError(f'找不到 translations.json: {work_root}')
        job['stage'] = '清洗/排版/QA/导出 PDF'
        push_job_log(job, f'>>> run_finish(title={title}, redo_clean=True, skip_qa_ocr=False)')
        ret = pipeline.run_finish(
            work_root, src, profile_path, ch_int,
            title=title, redo_clean=True, skip_qa_ocr=False,
        )
        job['stage'] = '完成'
        job['result'] = make_json_safe(ret)
        push_job_log(job, f'>>> run_finish 完成: {ret}')
        return

    raise ValueError(f'未知 action: {action}')


def make_json_safe(obj):
    if isinstance(obj, dict):
        return {str(k): make_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [make_json_safe(v) for v in obj]
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    return str(obj)


def job_thread_main(job_id, spec):
    with JOBS_LOCK:
        job = JOBS.get(job_id)
    if job is None:
        return
    orig_out, orig_err = sys.stdout, sys.stderr
    writer_out = JobLogWriter(job, orig_out)
    writer_err = JobLogWriter(job, orig_err)
    job['_writer'] = writer_out
    try:
        with PIPELINE_LOCK:
            with contextlib.redirect_stdout(writer_out), contextlib.redirect_stderr(writer_err):
                run_pipeline_action(job, spec)
        with JOBS_LOCK:
            job['status'] = 'done'
            job['finished_at'] = time.time()
    except Exception as e:
        tb = traceback.format_exc()
        job['log'].append(f'[ERROR] {e}')
        for line in tb.strip().splitlines()[-15:]:
            job['log'].append(line)
        job['stage'] = '出错'
        job['result'] = {'error': str(e)}
        with JOBS_LOCK:
            job['status'] = 'error'
            job['finished_at'] = time.time()
    finally:
        try:
            writer_out.flush()
            writer_err.flush()
        except Exception:
            pass
        job.pop('_writer', None)


def public_job(job):
    d = {k: copy.deepcopy(v) for k, v in job.items() if not k.startswith('_')}
    return d


def start_background_job(spec):
    with JOBS_LOCK:
        for j in JOBS.values():
            if j['status'] == 'running':
                raise HTTPException(409, '已有后台流水线任务正在运行，请等待其完成后再启动新任务。')
        job_id = uuid.uuid4().hex[:12]
        job = {
            'job_id': job_id,
            'status': 'running',
            'stage': '排队启动',
            'log': [],
            'started_at': time.time(),
            'finished_at': None,
            'result': None,
            'work': spec.get('work'),
            'ch': int(spec.get('ch')),
            'action': spec.get('action'),
        }
        JOBS[job_id] = job
    t = threading.Thread(target=job_thread_main, args=(job_id, spec), daemon=True)
    t.start()
    return job_id


# ---------------- 页面与配置接口 ----------------

@app.get('/')
def index():
    return FileResponse(STATIC_HTML)


@app.get('/api/config')
def get_config():
    return masked_config(load_config())


@app.put('/api/config')
def put_config(payload: dict = Body(...)):
    cfg = load_config()
    for field in ('model', 'base_url'):
        if field in payload and isinstance(payload[field], str):
            cfg[field] = payload[field].strip()
    if 'api_key' in payload:
        new_key = str(payload['api_key'] or '').strip()
        if new_key and '****' not in new_key:
            cfg['api_key'] = new_key
    if 'proxy' in payload:
        cfg['proxy'] = str(payload['proxy'] or '').strip()
    for num_field in ('api_timeout_s', 'api_concurrency'):
        if num_field in payload and payload[num_field] is not None:
            try:
                cfg[num_field] = int(payload[num_field])
            except (TypeError, ValueError):
                pass
    if 'vision_enabled' in payload and payload['vision_enabled'] is not None:
        cfg['vision_enabled'] = bool(payload['vision_enabled'])
    save_json(CONFIG_PATH, cfg)
    return masked_config(cfg)


@app.get('/api/profiles')
def get_profiles():
    out = []
    if os.path.isdir(PROFILES_DIR):
        for fn in sorted(os.listdir(PROFILES_DIR)):
            if not fn.endswith('.json'):
                continue
            key = fn[:-5]
            try:
                with open(os.path.join(PROFILES_DIR, fn), encoding='utf-8') as f:
                    data = json.load(f)
                out.append(public_profile(key, data))
            except Exception:
                continue
    return out


@app.put('/api/profiles/{key}')
def put_profile(key: str, payload: dict = Body(...)):
    p = profile_path_for(key)
    with open(p, encoding='utf-8') as f:
        data = json.load(f)
    if 'name' in payload and str(payload['name'] or '').strip():
        data['name'] = str(payload['name']).strip()
    if 'glossary' in payload and isinstance(payload['glossary'], dict):
        gl = {}
        for k, v in payload['glossary'].items():
            ks = str(k or '').strip()
            if ks:
                gl[ks] = str(v or '').strip()
        data['glossary'] = gl
    if 'protected_terms' in payload and isinstance(payload['protected_terms'], list):
        seen = set()
        terms = []
        for t in payload['protected_terms']:
            ts = str(t or '').strip()
            if ts and ts not in seen:
                seen.add(ts)
                terms.append(ts)
        data['protected_terms'] = terms
    save_json(p, data)
    return public_profile(key, data)


# ---------------- 流水线任务与审校数据接口 ----------------

@app.post('/api/runs/start')
def runs_start(payload: dict = Body(...)):
    action = payload.get('action')
    if action not in ('auto', 'prepare', 'finish'):
        raise HTTPException(400, f'不支持的 action: {action!r}')
    work = payload.get('work')
    profile_path_for(work)
    try:
        ch = int(payload.get('ch'))
    except (TypeError, ValueError):
        raise HTTPException(400, '话数必须是整数')
    if ch <= 0:
        raise HTTPException(400, '话数必须为正整数')
    translator_mode = payload.get('translator') or ('vision_api' if action == 'auto' else 'manual')
    if translator_mode not in ('vision_api', 'text_api', 'manual', 'machine'):
        raise HTTPException(400, f'不支持的 translator: {translator_mode!r}')

    _, work_root, _, _, _ = resolve_work_ch_dirs(work, ch)
    os.makedirs(work_root, exist_ok=True)

    if action == 'finish':
        title = (payload.get('title') or '').strip() or (read_meta(work_root).get('title') or '').strip()
        if not title:
            raise HTTPException(400, '缺少标题：请先填写标题（或先运行自动翻译生成标题）。')
        if not os.path.isfile(os.path.join(work_root, 'translations.json')):
            raise HTTPException(400, '该任务尚无 translations.json，请先运行前段或全自动。')

    spec = {
        'work': work,
        'ch': ch,
        'action': action,
        'title': payload.get('title') or '',
        'translator': translator_mode,
    }
    job_id = start_background_job(spec)
    return {'job_id': job_id}


@app.get('/api/runs/jobs/{job_id}')
def get_job(job_id: str):
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if job is None:
            raise HTTPException(404, '任务不存在（服务重启后内存任务记录会清空）')
        return public_job(job)


@app.get('/api/runs/active_job')
def active_job():
    with JOBS_LOCK:
        running = [j for j in JOBS.values() if j['status'] == 'running']
        if running:
            return {'job': public_job(running[-1])}
        all_jobs = sorted(JOBS.values(), key=lambda j: j.get('started_at', 0), reverse=True)
        return {'job': public_job(all_jobs[0]) if all_jobs else None}


@app.get('/api/runs/list')
def runs_list():
    cfg = load_config()
    runs_base = cfg_subdir(cfg, 'runs_dir', 'runs')
    src_base_root = cfg_subdir(cfg, 'sources_dir', 'sources')
    out = []
    if not os.path.isdir(runs_base):
        return out
    for work in sorted(os.listdir(runs_base)):
        work_dir = os.path.join(runs_base, work)
        if not os.path.isdir(work_dir) or work.startswith('.'):
            continue
        for ch_name in sorted(os.listdir(work_dir)):
            if not ch_name.startswith('ch'):
                continue
            m = re.fullmatch(r'ch0*(\d+)', ch_name)
            if not m:
                continue
            ch_int = int(m.group(1))
            work_root = os.path.join(work_dir, ch_name)
            trans_path = os.path.join(work_root, 'translations.json')
            if not os.path.isfile(trans_path):
                continue
            try:
                with open(trans_path, encoding='utf-8') as f:
                    trans = json.load(f)
            except Exception:
                trans = {}
            pages = len(trans) if isinstance(trans, dict) else 0
            units = sum(len(v) for v in trans.values() if isinstance(v, list)) if isinstance(trans, dict) else 0
            meta = read_meta(work_root)
            mtime = os.path.getmtime(trans_path)
            meta_path = os.path.join(work_root, 'meta.json')
            if os.path.isfile(meta_path):
                mtime = max(mtime, os.path.getmtime(meta_path))
            out.append({
                'work': work,
                'ch': ch_int,
                'work_root': work_root,
                'src': os.path.join(src_base_root, work, ch_name),
                'title': meta.get('title') or '',
                'pages': pages,
                'units': units,
                'has_translated': os.path.isdir(os.path.join(work_root, 'translated')),
                'mtime': mtime,
            })
    out.sort(key=lambda x: x['mtime'], reverse=True)
    return out


@app.get('/api/runs/detail')
def runs_detail(work: str = Query(...), ch: str = Query(...)):
    src, work_root, ch_int, _, _ = resolve_work_ch_dirs(work, ch)
    trans_path = os.path.join(work_root, 'translations.json')
    if not os.path.isfile(trans_path):
        raise HTTPException(404, f'尚未生成 translations.json（{work_root}），请先运行前段或全自动。')
    with open(trans_path, encoding='utf-8') as f:
        trans = json.load(f)
    meta = read_meta(work_root)
    qa_path = os.path.join(work_root, 'QA_report.md')
    qa_text = ''
    if os.path.isfile(qa_path):
        with open(qa_path, encoding='utf-8') as f:
            qa_text = f.read()
    qa_errors = None
    qa_warnings = None
    qa_json_path = os.path.join(work_root, 'qa_result.json')
    if os.path.isfile(qa_json_path):
        try:
            with open(qa_json_path, encoding='utf-8') as f:
                qr = json.load(f)
            if isinstance(qr.get('errors'), list):
                qa_errors = len(qr['errors'])
            if isinstance(qr.get('warnings'), list):
                qa_warnings = len(qr['warnings'])
        except Exception:
            pass
    translated_dir = os.path.join(work_root, 'translated')
    return {
        'work_root': work_root,
        'src': src,
        'meta': meta,
        'trans': trans,
        'qa_text': qa_text,
        'qa_errors': qa_errors,
        'qa_warnings': qa_warnings,
        'pdf': find_pdf_path(work_root, ch_int, meta.get('title') or ''),
        'page_images': list_page_images(src),
        'translated_images': list_page_images(translated_dir),
    }


@app.put('/api/runs/translations')
def put_translations(payload: dict = Body(...)):
    work = payload.get('work')
    ch = payload.get('ch')
    src, work_root, ch_int, _, _ = resolve_work_ch_dirs(work, ch)
    trans_path = os.path.join(work_root, 'translations.json')
    if not os.path.isfile(trans_path):
        raise HTTPException(404, 'translations.json 不存在')
    with open(trans_path, encoding='utf-8') as f:
        trans = json.load(f)

    updates = payload.get('updates') or {}
    index = {}
    for pg, units in trans.items():
        if isinstance(units, list):
            for u in units:
                if isinstance(u, dict) and 'uid' in u:
                    index[u['uid']] = u

    updated_count = 0
    for uid, fields in updates.items():
        if uid not in index or not isinstance(fields, dict):
            continue
        unit = index[uid]
        for k, v in fields.items():
            if k not in EDITABLE_FIELDS:
                continue
            if k in BOOL_FIELDS:
                v = bool(v)
            elif k == 'h_target':
                try:
                    v = int(round(float(v)))
                except (TypeError, ValueError):
                    continue
            elif k in ('zh', 'jp', 'mode_hint'):
                v = '' if v is None else str(v)
            unit[k] = v
        updated_count += 1

    save_json(trans_path, trans)

    title = str(payload.get('title') or '').strip()
    if title:
        meta = read_meta(work_root)
        meta['title'] = title
        save_json(os.path.join(work_root, 'meta.json'), meta)

    return {'trans': trans, 'updated': updated_count, 'title': title or read_meta(work_root).get('title') or ''}


@app.post('/api/runs/rerender')
def runs_rerender(payload: dict = Body(...)):
    work = payload.get('work')
    ch = payload.get('ch')
    profile_path = profile_path_for(work)
    src, work_root, ch_int, _, _ = resolve_work_ch_dirs(work, ch)
    if not os.path.isfile(os.path.join(work_root, 'translations.json')):
        raise HTTPException(400, 'translations.json 不存在，无法重排')

    export_pdf = bool(payload.get('export_pdf'))
    title_in = str(payload.get('title') or '').strip()
    pages = payload.get('pages')
    if pages is not None:
        if not isinstance(pages, list):
            raise HTTPException(400, 'pages 必须为页码字符串数组或 null')
        pages = [str(p) for p in pages]

    if not PIPELINE_LOCK.acquire(blocking=False):
        raise HTTPException(409, '后台流水线任务正在运行，请稍后再重排或导出。')

    orig_out, orig_err = sys.stdout, sys.stderr
    buf = io.StringIO()
    try:
        import pipeline
        meta_before = read_meta(work_root)
        prev_title = meta_before.get('title') or ''
        if export_pdf and not (title_in or prev_title):
            raise HTTPException(400, '导出 PDF 需要标题，请先在标题框填写标题。')
        title = title_in or prev_title or '预览'
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
            if export_pdf:
                ret = pipeline.run_finish(
                    work_root, src, profile_path, ch_int,
                    title=title_in or prev_title,
                    redo_clean=True, skip_qa_ocr=False,
                )
            else:
                pipeline.clean_pages(work_root, src, pages=pages)
                ret = pipeline.run_finish(
                    work_root, src, profile_path, ch_int,
                    title=title, redo_clean=False, skip_qa_ocr=True,
                )
        # 若本次只是无标题预览导致 run_finish 写入了占位标题“预览”，恢复原 meta 标题
        meta_after = read_meta(work_root)
        if not title_in and not prev_title and meta_after.get('title') == '预览':
            meta_after.pop('title', None)
            save_json(os.path.join(work_root, 'meta.json'), meta_after)

        ret_safe = make_json_safe(ret or {})
        qa_errors = ret_safe.get('qa_errors')
        qa_warnings = ret_safe.get('qa_warnings')
        qa_text = ret_safe.get('qa_text') or ''
        qa_json_path = os.path.join(work_root, 'qa_result.json')
        if (qa_errors is None or qa_warnings is None) and os.path.isfile(qa_json_path):
            try:
                with open(qa_json_path, encoding='utf-8') as f:
                    qr = json.load(f)
                qa_errors = len(qr.get('errors') or [])
                qa_warnings = len(qr.get('warnings') or [])
            except Exception:
                pass
        qa_md_path = os.path.join(work_root, 'QA_report.md')
        if not qa_text and os.path.isfile(qa_md_path):
            with open(qa_md_path, encoding='utf-8') as f:
                qa_text = f.read()

        result_info = dict(ret_safe)
        result_info['qa_errors'] = qa_errors
        result_info['qa_warnings'] = qa_warnings
        result_info['qa_text'] = qa_text
        result_info['pdf'] = ret_safe.get('pdf') or find_pdf_path(work_root, ch_int, title)

        # 预览图 URL：取第一个请求页或排序第一页
        pg_list = sorted(list_page_images(os.path.join(work_root, 'translated')).keys())
        target_pg = (pages[0] if pages else (pg_list[0] if pg_list else None))
        if target_pg and len(target_pg) < 2 and target_pg.isdigit():
            padded = target_pg.zfill(2)
            if padded in list_page_images(os.path.join(work_root, 'translated')):
                target_pg = padded
        t_map = list_page_images(os.path.join(work_root, 'translated'))
        preview_path = t_map.get(target_pg, '') if target_pg else ''
        preview_url = ('/api/image?path=' + urllib.parse.quote(preview_path)) if preview_path else ''
        return {
            'result': result_info,
            'preview_path': preview_path,
            'preview_url': preview_url,
            'log_tail': buf.getvalue().splitlines()[-30:],
        }
    except HTTPException:
        raise
    except Exception as e:
        detail = f'{e}\n\n最近日志:\n' + '\n'.join(buf.getvalue().splitlines()[-30:])
        raise HTTPException(500, detail)
    finally:
        PIPELINE_LOCK.release()


@app.get('/api/image')
def get_image(path: str = Query(...)):
    full = ensure_under_root(path)
    if os.path.splitext(full)[1].lower() not in IMG_EXTS:
        raise HTTPException(400, '只允许读取图片文件')
    if not os.path.isfile(full):
        raise HTTPException(404, f'图片不存在: {full}')
    return FileResponse(full, headers={'Cache-Control': 'no-store'})


@app.get('/api/pdf')
def get_pdf(path: str = Query(...)):
    full = ensure_under_root(path)
    if os.path.splitext(full)[1].lower() != '.pdf':
        raise HTTPException(400, '只允许下载 PDF 文件')
    if not os.path.isfile(full):
        raise HTTPException(404, f'PDF 不存在: {full}')
    return FileResponse(full, media_type='application/pdf', filename=os.path.basename(full))


def main(port=8765):
    url = f'http://127.0.0.1:{int(port)}/'
    threading.Timer(1.0, webbrowser.open, args=(url,)).start()
    uvicorn.run(app, host='127.0.0.1', port=int(port), access_log=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='漫画汉化本地审校网页服务')
    parser.add_argument('--port', type=int, default=8765, help='监听端口（默认 8765）')
    args = parser.parse_args()
    main(port=args.port)
