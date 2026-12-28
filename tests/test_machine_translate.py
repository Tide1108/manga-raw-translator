# -*- coding: utf-8 -*-
"""Offline unit tests for free machine-translation fallback (mocked HTTP, zero network)."""
import io
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / 'src') not in sys.path:
    sys.path.insert(0, str(ROOT / 'src'))

import machine_translate as mt  # noqa: E402


class _FakeResp(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
        return False


class _FakeOpener:
    def __init__(self, routes):
        self.routes = routes
        self.calls = []

    def open(self, req, timeout=None):
        url = req.full_url
        self.calls.append(url)
        for prefix, handler in self.routes:
            if url.startswith(prefix):
                res = handler(url) if callable(handler) else handler
                if isinstance(res, Exception):
                    raise res
                return _FakeResp(json.dumps(res, ensure_ascii=False).encode('utf-8'))
        raise OSError(f'unexpected url: {url}')


def test_google_gtx_concatenates_segments(monkeypatch):
    fake = _FakeOpener([
        ('https://translate.googleapis.com/', [[['你好', 'こんにちは'], ['世界', '世界']]])
    ])
    monkeypatch.setattr(mt, '_build_opener', lambda proxy=None: fake)
    assert mt.translate_google_gtx('こんにちは世界') == '你好世界'


def test_mymemory_extracts_translated_text(monkeypatch):
    fake = _FakeOpener([
        ('https://api.mymemory.translated.net/', {'responseStatus': 200, 'responseData': {'translatedText': '别过来'}})
    ])
    monkeypatch.setattr(mt, '_build_opener', lambda proxy=None: fake)
    assert mt.translate_mymemory('近づくな') == '别过来'


def test_translate_one_falls_back_to_mymemory(monkeypatch):
    fake = _FakeOpener([
        ('https://translate.googleapis.com/', TimeoutError('blocked')),
        ('https://api.mymemory.translated.net/', {'responseStatus': 200, 'responseData': {'translatedText': '是的'}}),
    ])
    monkeypatch.setattr(mt, '_build_opener', lambda proxy=None: fake)
    zh, backend = mt.translate_one('はい', retries=2)
    assert zh == '是的' and backend == 'mymemory'
    assert any('mymemory' in u for u in fake.calls)


def test_translate_units_skip_and_failure_handling(monkeypatch):
    def fake_translate(text, proxy=None, timeout=20, retries=2):
        if 'ダメ' in text:
            raise RuntimeError('all backends down')
        return f'译:{text}', 'google-gtx'

    monkeypatch.setattr(mt, 'translate_one', fake_translate)
    units = [
        {'uid': 'u1', 'jp': 'こんにちは', 'ts': True},
        {'uid': 'u2', 'jp': 'ダメージ', 'ts': True},
        {'uid': 'u3', 'jp': '保留原文', 'ts': False},
    ]
    entries, failed, _bk = mt.translate_units(units, max_workers=2)
    assert entries['u1']['zh'] == '译:こんにちは'
    assert entries['u2']['style'] == 'skip' and entries['u2']['zh'] == ''
    assert entries['u3']['style'] == 'skip' and entries['u3']['zh'] == ''
    assert failed == ['u2']
