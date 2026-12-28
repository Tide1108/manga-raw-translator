# 漫画生肉翻译 (manga-raw-translator)

[中文主文档 (README)](README.md) ｜ [中文使用说明](使用说明.md)

**只提供自动切图、翻译与自动贴图功能，生肉资源要自己找，或者这里有一部分链接，但相当有限。可以选用机翻但效果应该不太好，最好接API，我测试的翻译成本大概是几分钱一话。**

CPU-friendly Japanese-manga → Chinese vertical-typeset translation pipeline. Local images (single pages or long strips with automatic gutter slicing) in, PDF out. Three translation modes: vision API (recommended, costs only a few cents per chapter), free machine translation (`--translator machine`, no API key needed, lower quality), and manual review.

## Highlights

- **Runs fully offline on CPU**: RT-DETR ONNX bubble/text detection, `manga-ocr` Japanese OCR, and LaMa inpainting — no GPU or CUDA required.
- **Continuity-aware text erasure** (`src/texture_fill.py`): glyph-level tight masks with bubble-wall protection. Flat-fills pure white balloons and samples surrounding pixel continuity on screentones/art backgrounds instead of painting white blocks.
- **Polarity guards & local QA self-repair**: fixes white-on-black text mislabeled as dark and vice versa, protects footer watermarks, skips dubious hollow SFX guesses, and runs up to 2 local layout/clean repair rounds without extra translation API calls.
- **Resumable multi-chapter batching** (`src/batch.py`): isolated per-chapter subprocesses, heartbeats, persistent state, and circuit-breaker halts on source or persistent QA failures.
- **Local review web app** (`http://127.0.0.1:8765`): edit translations, toggle horizontal/vertical or white-text styles, preview single pages, export PDF, and edit glossaries.
- Vertical CJK punctuation mapping, particle attachment, and glossary-driven segmentation protection so character names never split across columns.

## Quickstart

1. **Setup environment & download models** (Python 3.11–3.12):
   ```bash
   python setup_env.py
   # Optional mirrors:
   # python setup_env.py --mirror https://pypi.tuna.tsinghua.edu.cn/simple
   # .venv/Scripts/python.exe -m src.asset_fetch --hf-endpoint https://hf-mirror.com
   ```
2. **Bring your own LLM API**: `base_url`, `model`, and `api_key` are all left **blank** by default (no provider is pre-selected or hardcoded). Fill them in `config.json` (created from `config.example.json`) or in the review UI. You must supply an OpenAI-compatible `/chat/completions` multimodal endpoint and a vision-capable model name. `text_model` is optional (falls back to `model`). Keep `config.json` private — it is gitignored.
3. **Self-check** (offline by default):
   ```bash
   .venv/Scripts/python.exe -m src.cli selfcheck        # add --api to test LLM connectivity
   ```
4. **Prepare inputs**: place pre-sliced single-page images (`.png`/`.jpg`/`.webp`, ideally ≥1000×1400 px) into `sources/<work>/ch<N>/` (or a `.zip`/`.cbz`), and copy `profiles/example.json` to `profiles/<work>.json` with your series name and glossary. Input filenames are normalized to ordered `01.png`, `02.png`… (or `001.png` for >99 pages).

## Run

```bash
# Single chapter
.venv/Scripts/python.exe -m src.cli auto --work <work> --ch 1 --src D:/raw/ch01 --title "Title"

# Multi-chapter resumable batch (expects ch1/, ch2/ ... or ch1.zip under --src-root)
.venv/Scripts/python.exe -m src.cli batch --work <work> --src-root D:/raw

# Local web review UI
.venv/Scripts/python.exe -m src.cli review --port 8765
```

Batch exit codes: `0` = all completed; `3` = halted on missing/invalid local source; `4` = halted on unresolved QA errors (default) or repeated worker failures; `99` = unexpected orchestrator crash. Heartbeats and state live in `runs/<work>/batch_*.json`.

## License & third-party notices

Code: Apache-2.0 (`LICENSE`). Models and fonts retain their own licenses — see `THIRD_PARTY_NOTICES.md` and `fonts/OFL.txt`.

Only process images you have the legal right to use. Model weights are downloaded from their upstream repositories on demand and are not redistributed inside the git repo.
