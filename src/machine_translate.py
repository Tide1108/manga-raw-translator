# -*- coding: utf-8 -*-
"""Free machine-translation fallback (no API key required).

Uses public free endpoints (Google gtx endpoint first, MyMemory as backup) for JA -> ZH.
These are unofficial public endpoints: quality is below LLM vision translation and
rate limits / network availability may vary by region. No API key is needed or sent.
"""
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"


def _build_opener(proxy=None):
    proxy = (proxy or '').strip()
    if proxy:
        return urllib.request.build_opener(urllib.request.ProxyHandler({'http': proxy, 'https': proxy}))
    return urllib.request.build_opener()


def translate_google_gtx(text, opener=None, timeout=20):
    """Translate Japanese text to Simplified Chinese via Google's free gtx endpoint."""
    if opener is None:
        opener = _build_opener()
    qs = urllib.parse.urlencode({'client': 'gtx', 'sl': 'ja', 'tl': 'zh-CN', 'dt': 't', 'q': text})
    url = 'https://translate.googleapis.com/translate_a/single?' + qs
    req = urllib.request.Request(url, headers={'User-Agent': UA})
    with opener.open(req, timeout=timeout) as r:
        data = json.loads(r.read().decode('utf-8'))
    if not isinstance(data, list) or not data or not isinstance(data[0], list):
        raise ValueError(f'unexpected google gtx payload: {str(data)[:120]}')
    out = ''.join(str(seg[0] or '') for seg in data[0] if isinstance(seg, list) and seg).strip()
    if not out:
        raise ValueError('empty google gtx translation')
    return out


def translate_mymemory(text, opener=None, timeout=20):
    """Fallback free translation via MyMemory public API (ja -> zh-CN)."""
    if opener is None:
        opener = _build_opener()
    qs = urllib.parse.urlencode({'q': text, 'langpair': 'ja|zh-CN'})
    url = 'https://api.mymemory.translated.net/get?' + qs
    req = urllib.request.Request(url, headers={'User-Agent': UA})
    with opener.open(req, timeout=timeout) as r:
        data = json.loads(r.read().decode('utf-8'))
    if int(data.get('responseStatus') or 0) != 200:
        raise ValueError(f'mymemory status {data.get("responseStatus")}')
    out = str((data.get('responseData') or {}).get('translatedText') or '').strip()
    if not out or 'MYMEMORY WARNING' in out.upper():
        raise ValueError(f'mymemory warning/empty: {out[:60]}')
    return out


def translate_one(text, proxy=None, timeout=20, retries=2):
    """Translate one Japanese string; tries Google gtx then MyMemory with bounded retries."""
    opener = _build_opener(proxy)
    last_err = None
    backends = (('google-gtx', translate_google_gtx), ('mymemory', translate_mymemory))
    for attempt in range(max(1, retries)):
        for name, fn in backends:
            try:
                zh = fn(text, opener=opener, timeout=timeout)
                return zh, name
            except Exception as e:
                last_err = e
        time.sleep(0.8 * (attempt + 1))
    raise RuntimeError(f'machine translate failed after {retries} rounds: {type(last_err).__name__}: {last_err}')


def translate_units(units, proxy=None, max_workers=4, timeout=20, on_item_done=None):
    """Translate all ts=True units of a page. Returns (entries_dict, failed_uids_list, backend_counts)."""
    entries = {}
    failed = []
    backend_counts = {'google-gtx': 0, 'mymemory': 0}
    todo = [u for u in units if u.get('ts', True) and str(u.get('jp') or '').strip()]
    for u in units:
        if u['uid'] not in {x['uid'] for x in todo}:
            entries[u['uid']] = {'style': 'skip', 'zh': '', 'jp': u.get('jp', '')}

    if not todo:
        return entries, failed, backend_counts

    def worker(u):
        zh, bname = translate_one(u['jp'], proxy=proxy, timeout=timeout, retries=2)
        return u['uid'], zh, bname

    with ThreadPoolExecutor(max_workers=max(1, min(8, int(max_workers)))) as ex:
        futs = {ex.submit(worker, u): u for u in todo}
        for fut in as_completed(futs):
            u = futs[fut]
            try:
                uid, zh, bname = fut.result()
                entries[uid] = {'zh': zh, 'jp': u.get('jp', '')}
                backend_counts[bname] = backend_counts.get(bname, 0) + 1
            except Exception:
                failed.append(u['uid'])
                entries[u['uid']] = {'style': 'skip', 'zh': '', 'jp': u.get('jp', '')}
            if on_item_done:
                try:
                    on_item_done(len(entries))
                except Exception:
                    pass
    return entries, failed, backend_counts
