# -*- coding: utf-8 -*-
"""Chinese vertical-typesetting word segmentation.

Protected names/terms are NOT hardcoded here: layout_v2.load_protected() registers
the active profile's glossary / protected_terms into jieba at runtime.
"""
import jieba

jieba.setLogLevel(20)

PUNCT = set('，。？！、：；')
ATTACH_PARTICLES = set('了着的地得吗呢吧啊过')
OPEN_BR = set('“〈《「『（(')
CLOSE_BR = set('”〉》」』）)')


def segment_units(txt):
    """Return word/punctuation units. A quoted phrase can break *inside* at word boundaries,
    with the opening quote glued to the first unit and the closing quote glued to the last.
    Grammatical particles (的/了/吗...) stay attached to the preceding word so a vertical
    column never starts with a dangling particle.
    """
    toks = []; pending = ''
    for t in jieba.lcut(txt):
        if t in OPEN_BR:
            pending += t; continue
        if t in CLOSE_BR:
            if toks:
                toks[-1] += t
            else:
                toks.append(t)
            continue
        if t in PUNCT:
            if toks and not pending:
                toks[-1] += t
            else:
                toks.append(pending + t); pending = ''
        elif all(ch in '—…～' for ch in t) and t:
            if toks and not pending and all(ch in '—…～' for ch in toks[-1]):
                toks[-1] += t
            else:
                toks.append(pending + t); pending = ''
        else:
            toks.append(pending + t); pending = ''
    if pending:
        toks.append(pending)
    merged = []
    for t in toks:
        core = t.rstrip('，。？！、：；”’」』〉）')
        if core in ATTACH_PARTICLES and merged and not (merged[-1] and merged[-1][-1] in '，。？！、：；'):
            merged[-1] += t
        else:
            merged.append(t)
    return merged
