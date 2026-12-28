# -*- coding: utf-8 -*-
"""Pytest path setup: flat src/ imports without installing the toolkit."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
for _p in (str(SRC_DIR), str(ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
