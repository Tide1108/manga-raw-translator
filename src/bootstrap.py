# -*- coding: utf-8 -*-
"""Toolkit-local paths and configuration bootstrap (self-contained, portable)."""
import os, sys, json

sys.dont_write_bytecode = True
ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
SRC_DIR = os.path.join(ROOT, 'src')
MODELS_DIR = os.environ.get('MANGA_TOOLKIT_MODELS_DIR') or os.path.join(ROOT, 'models')
DETECTOR_PATH = os.path.join(MODELS_DIR, 'detector.onnx')
LAMA_PATH = os.path.join(MODELS_DIR, 'big-lama.pt')
MOCR_DIR = os.path.join(MODELS_DIR, 'manga-ocr')
HF_LOCAL = os.path.join(ROOT, '.hf_local')
os.environ.setdefault('HF_HOME', HF_LOCAL)
os.environ.setdefault('PYTHONIOENCODING', 'utf-8')

if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

DEFAULT_CONFIG = {
    'api_key': '',
    'base_url': '',
    'model': '',
    'text_model': '',
    'vision_enabled': True,
    'proxy': '',
    'api_timeout_s': 180,
    'api_concurrency': 6,
    'out_dir': 'output/pdf',
    'extras_dir': 'output',
    'sources_dir': 'sources',
    'runs_dir': 'runs',
}


def resolve_root_path(p):
    """Resolve a relative path against toolkit ROOT (used for fonts, out_dir, etc.)."""
    if not p:
        return p
    return p if os.path.isabs(p) else os.path.normpath(os.path.join(ROOT, p))


def load_config():
    cfg = dict(DEFAULT_CONFIG)
    p = os.path.join(ROOT, 'config.json')
    if os.path.exists(p):
        with open(p, encoding='utf-8') as f:
            cfg.update(json.load(f) or {})
    return cfg


def load_profile(p):
    if isinstance(p, dict):
        return p
    with open(p, encoding='utf-8') as f:
        return json.load(f)
