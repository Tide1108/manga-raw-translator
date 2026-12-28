#!/usr/bin/env python3
"""Lightweight model/font downloader and verifier for manga-toolkit.

Only depends on the Python standard library and ``requests``. No torch,
transformers, or cv2 imports are needed to fetch or verify assets.

Usage (both invocation styles are supported):
    python src/asset_fetch.py --help
    python -m src.asset_fetch --check
    python src/asset_fetch.py --only detector,lama,ocr
    python src/asset_fetch.py --only fonts --proxy http://127.0.0.1:7890

Manifest provenance (verified against the reference offline models):
- detector.onnx: upstream repository ``ogkalu/comic-text-and-bubble-detector``
  has a 168,481,531-byte fp32 ``detector.onnx`` plus ``detector-v4-s_int8.onnx``
  (11,120,765 bytes). The bundled reference detector is the int8 v4-s model;
  its full SHA256 matches the downloaded upstream ``detector-v4-s_int8.onnx``.
  It is saved locally as ``models/detector.onnx``.
- big-lama.pt: GitHub release ``Sanster/models`` tag ``add_big_lama``; HTTP 200
  Content-Length 205,669,692 and first/last 64 KiB match the local copy.
- manga-ocr: pinned revision ``aa6573bd10b0d446cbf622e29c3e084914df9741`` of
  ``kha-white/manga-ocr-base``. Small files' full SHA256 match upstream;
  ``pytorch_model.bin`` Content-Length (444,135,475) and first/last 64 KiB
  match the local copy, whose SHA256 is pinned below.
- fonts: optional fallback group (not downloaded by default). Bundled local
  fonts are instanced files whose byte size differs slightly from Google's
  variable-font originals, so ``sha256`` is null and local verification checks
  existence/non-emptiness; fresh downloads still verify Content-Length/size.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Iterable, Mapping

import requests

ROOT = Path(__file__).resolve().parents[1]

HF_ENDPOINT_DEFAULT = "https://huggingface.co"
OCR_REVISION = "aa6573bd10b0d446cbf622e29c3e084914df9741"
USER_AGENT = "manga-toolkit/1.0"
TIMEOUT = (15, 60)
CHUNK_SIZE = 256 * 1024
MIN_PROGRESS_SIZE = 1024 * 1024  # Only print live progress for files >= 1 MiB.

# Default download set: all model groups, excluding the bundled fonts group.
DEFAULT_MODEL_GROUPS = ("detector", "lama", "ocr")

MANIFEST: dict[str, Any] = {
    "detector": {
        "description": "Comic text and bubble detector (ONNX int8)",
        "files": [
            {
                "path": "models/detector.onnx",
                "url": (
                    "https://huggingface.co/ogkalu/comic-text-and-bubble-detector/"
                    "resolve/main/detector-v4-s_int8.onnx"
                ),
                "size": 11120765,
                "sha256": "5fe9e4f576e49d4e7e8b0e029d6d3cdc252abd4694113e1cae120e62c931ea79",
            }
        ],
    },
    "lama": {
        "description": "Big-LaMa inpainting model (TorchScript)",
        "files": [
            {
                "path": "models/big-lama.pt",
                "url": (
                    "https://github.com/Sanster/models/releases/download/"
                    "add_big_lama/big-lama.pt"
                ),
                "size": 205669692,
                "sha256": "344c77bbcb158f17dd143070d1e789f38a66c04202311ae3a258ef66667a9ea9",
            }
        ],
    },
    "ocr": {
        "description": f"manga-ocr-base ({OCR_REVISION[:8]})",
        "revision": OCR_REVISION,
        "files": [
            {
                "path": f"models/manga-ocr/{name}",
                "url": (
                    "https://huggingface.co/kha-white/manga-ocr-base/resolve/"
                    f"{OCR_REVISION}/{name}"
                ),
                "size": size,
                "sha256": digest,
            }
            for name, size, digest in [
                (
                    "config.json",
                    77546,
                    "8c0e395de8fa699daaac21aee33a4ba9bd1309cfbff03147813d2a025f39f349",
                ),
                (
                    "preprocessor_config.json",
                    228,
                    "af4eb4d79cf61b47010fc0bc9352ee967579c417423b4917188d809b7e048948",
                ),
                (
                    "pytorch_model.bin",
                    444135475,
                    "c63e0bb5b3ff798c5991de18a8e0956c7ee6d1563aca6729029815eda6f5c2eb",
                ),
                (
                    "special_tokens_map.json",
                    112,
                    "303df45a03609e4ead04bc3dc1536d0ab19b5358db685b6f3da123d05ec200e3",
                ),
                (
                    "tokenizer_config.json",
                    486,
                    "d775ad1deac162dc56b84e9b8638f95ed8a1f263d0f56f4f40834e26e205e266",
                ),
                (
                    "vocab.txt",
                    24072,
                    "344fbb6b8bf18c57839e924e2c9365434697e0227fac00b88bb4899b78aa594d",
                ),
            ]
        ],
    },
    "fonts": {
        "description": "Noto Sans SC / Noto Serif SC (optional fallback)",
        "optional": True,
        # Bundled fonts are instanced files while upstream URLs serve variable
        # fonts: local files only get existence/size>0 checks (sha256 is null).
        "files": [
            {
                "path": "fonts/NotoSansSC-VF.ttf",
                "url": (
                    "https://raw.githubusercontent.com/google/fonts/main/ofl/"
                    "notosanssc/NotoSansSC%5Bwght%5D.ttf"
                ),
                "size": 17772300,
                "sha256": None,
            },
            {
                "path": "fonts/NotoSerifSC-VF.ttf",
                "url": (
                    "https://raw.githubusercontent.com/google/fonts/main/ofl/"
                    "notoserifsc/NotoSerifSC%5Bwght%5D.ttf"
                ),
                "size": 25125512,
                "sha256": None,
            },
        ],
    },
}


def _normalize_only(only: str | Iterable[str] | None) -> list[str]:
    """Normalize a ``--only`` string or iterable into valid group names."""
    if only is None:
        return list(DEFAULT_MODEL_GROUPS)
    raw_items = [only] if isinstance(only, str) else list(only)
    tokens: list[str] = []
    for item in raw_items:
        tokens.extend(part.strip().lower() for part in str(item).split(","))
    groups: list[str] = []
    for token in tokens:
        if token and token not in groups:
            groups.append(token)
    unknown = [g for g in groups if g not in MANIFEST]
    if unknown or not groups:
        raise ValueError(
            f"invalid or empty asset groups {unknown or tokens!r}; "
            f"choose from {', '.join(MANIFEST)}"
        )
    return groups


def _resolve_proxy(root: Path, proxy: str | None) -> tuple[str | None, bool]:
    """Return (proxy_url, disable_env_proxies).

    Priority: explicit argument > ``<root>/config.json`` key ``proxy`` >
    environment ``HTTPS_PROXY`` (then let requests fall back to other env proxies).
    An explicit empty string disables proxying entirely.
    """
    if proxy is not None:
        return (proxy or None), (proxy == "")
    cfg_path = root / "config.json"
    try:
        if cfg_path.is_file():
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            cfg_proxy = cfg.get("proxy") if isinstance(cfg, Mapping) else None
            if isinstance(cfg_proxy, str) and cfg_proxy.strip():
                return cfg_proxy.strip(), False
    except (OSError, ValueError) as exc:
        print(f"[asset_fetch] warning: could not read {cfg_path}: {exc}", flush=True)
    env_proxy = os.environ.get("HTTPS_PROXY") or os.environ.get("https_proxy")
    return (env_proxy or None), False


def _apply_hf_endpoint(url: str, endpoint: str) -> str:
    """Replace the default HuggingFace origin with ``hf_endpoint`` if given."""
    endpoint = (endpoint or HF_ENDPOINT_DEFAULT).rstrip("/")
    if endpoint != HF_ENDPOINT_DEFAULT and url.startswith(HF_ENDPOINT_DEFAULT + "/"):
        return endpoint + url[len(HF_ENDPOINT_DEFAULT):]
    return url


def _sha256_file(path: Path, cache: dict[str, tuple[int, int, str]]) -> str:
    st = path.stat()
    key = str(path)
    cached = cache.get(key)
    if cached and cached[0] == st.st_mtime_ns and cached[1] == st.st_size:
        return cached[2]
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    hexdigest = digest.hexdigest()
    cache[key] = (st.st_mtime_ns, st.st_size, hexdigest)
    return hexdigest


def _verify_existing(
    path: Path,
    expected_size: int | None,
    expected_sha256: str | None,
    hash_cache: dict[str, tuple[int, int, str]],
) -> tuple[bool, bool, str]:
    """Return (present, verified, detail) for a local target file."""
    if not path.is_file():
        return False, False, "missing"
    size = path.stat().st_size
    if size <= 0:
        return False, False, "file is empty (0 bytes)"
    if expected_sha256:
        if expected_size is not None and size != expected_size:
            return (
                True,
                False,
                f"size mismatch: {size:,} bytes, expected {expected_size:,}",
            )
        actual = _sha256_file(path, hash_cache)
        if actual != expected_sha256.lower():
            return True, False, f"sha256 mismatch: {actual[:16]}... != {expected_sha256[:16]}..."
        return True, True, f"{size:,} bytes, sha256 verified ({actual[:12]}...)"
    # sha256 is null (e.g. bundled instanced fonts vs upstream variable fonts).
    return True, True, f"{size:,} bytes, present (sha256 not pinned)"


def _remote_total(resp: requests.Response, offset: int) -> tuple[int | None, int | None]:
    """Extract (total_file_size, expected_bytes_this_response) from headers."""
    cr = resp.headers.get("Content-Range")
    if resp.status_code == 206 and cr and "/" in cr:
        tail = cr.rsplit("/", 1)[-1].strip()
        if tail.isdigit():
            total = int(tail)
            return total, max(0, total - offset)
    cl = resp.headers.get("Content-Length")
    if cl and cl.isdigit():
        length = int(cl)
        return offset + length, length
    return None, None


def _download_once(
    session: requests.Session,
    url: str,
    dest: Path,
    expected_size: int | None,
    expected_sha256: str | None,
    proxies: dict[str, str] | None,
    hash_cache: dict[str, tuple[int, int, str]],
) -> str:
    """Download one URL to ``<dest>.part.<pid>``, verify and atomically replace."""
    part = Path(f"{dest}.part.{os.getpid()}")
    part_size = part.stat().st_size if part.is_file() else 0
    if expected_size is not None and part_size > expected_size:
        part.unlink()
        part_size = 0

    headers = {"Range": f"bytes={part_size}-"} if part_size > 0 else {}
    with session.get(
        url,
        headers=headers,
        stream=True,
        allow_redirects=True,
        timeout=TIMEOUT,
        proxies=proxies,
    ) as resp:
        if resp.status_code == 416:
            # Stale/oversized partial file: discard so the next retry starts clean.
            part.unlink(missing_ok=True)
            raise RuntimeError("HTTP 416 Range Not Satisfiable; discarded stale .part file")
        if part_size > 0 and resp.status_code == 206:
            offset = part_size
            mode = "ab"
        elif resp.status_code == 200:
            # Server ignored Range (or fresh download): rewrite from scratch.
            offset = 0
            mode = "wb"
        else:
            resp.raise_for_status()
            raise RuntimeError(f"unexpected HTTP status {resp.status_code}")

        total_size, expected_response_bytes = _remote_total(resp, offset)
        if expected_size is not None and total_size is not None and total_size != expected_size:
            raise RuntimeError(
                f"remote size {total_size:,} != manifest expected {expected_size:,}"
            )
        known_total = total_size or expected_size

        written = 0
        start_time = time.monotonic()
        last_log = 0.0
        progress_open = False
        show_progress = bool(known_total and known_total >= MIN_PROGRESS_SIZE)
        part.parent.mkdir(parents=True, exist_ok=True)

        with part.open(mode) as fh:
            for chunk in resp.iter_content(chunk_size=CHUNK_SIZE):
                if not chunk:
                    continue
                fh.write(chunk)
                written += len(chunk)
                if show_progress:
                    now = time.monotonic()
                    if now - last_log >= 0.25:
                        last_log = now
                        elapsed = max(now - start_time, 1e-6)
                        speed_mbs = (written / elapsed) / (1024 * 1024)
                        done_mb = (offset + written) / (1024 * 1024)
                        total_mb = known_total / (1024 * 1024)
                        pct = min(100.0, (offset + written) * 100.0 / known_total)
                        print(
                            f"\r  {dest.name}: {pct:5.1f}% "
                            f"({done_mb:.1f}/{total_mb:.1f} MB, {speed_mbs:.2f} MB/s)",
                            end="",
                            flush=True,
                        )
                        progress_open = True
            fh.flush()
            os.fsync(fh.fileno())

    if progress_open:
        print(flush=True)

    if expected_response_bytes is not None and written != expected_response_bytes:
        raise IOError(f"Content-Length mismatch: received {written} of {expected_response_bytes} bytes")

    actual_size = part.stat().st_size
    if expected_size is not None and actual_size != expected_size:
        raise IOError(f"file size mismatch after download: {actual_size} != {expected_size}")

    if expected_sha256:
        digest = _sha256_file(part, {})
        if digest != expected_sha256.lower():
            part.unlink(missing_ok=True)  # Never resume a hash-corrupt partial file.
            raise ValueError(f"SHA256 mismatch: got {digest}, expected {expected_sha256}")
        hash_cache.pop(str(part), None)

    os.replace(part, dest)
    elapsed = max(time.monotonic() - start_time, 1e-6)
    avg_mbs = (written / elapsed) / (1024 * 1024)
    hash_cache.pop(str(dest), None)
    sha_note = f", sha256={expected_sha256[:12]}..." if expected_sha256 else ""
    return f"downloaded {actual_size:,} bytes ({actual_size / 1024 / 1024:.2f} MB, {avg_mbs:.2f} MB/s{sha_note})"


def _download_with_retries(
    session: requests.Session,
    url: str,
    dest: Path,
    expected_size: int | None,
    expected_sha256: str | None,
    proxies: dict[str, str] | None,
    hash_cache: dict[str, tuple[int, int, str]],
) -> tuple[bool, str]:
    """Retry failed downloads up to 3 times with 2s / 4s / 8s backoff."""
    max_retries = 3
    for attempt in range(max_retries + 1):
        try:
            detail = _download_once(
                session, url, dest, expected_size, expected_sha256, proxies, hash_cache
            )
            return True, detail
        except Exception as exc:
            if attempt < max_retries:
                delay = 2 ** (attempt + 1)  # 2s, 4s, 8s
                print(
                    f"\n  [retry] {dest.name}: {type(exc).__name__}: {exc}; "
                    f"retrying in {delay}s ({attempt + 1}/{max_retries})",
                    flush=True,
                )
                time.sleep(delay)
            else:
                return False, f"{type(exc).__name__}: {exc} (after {max_retries} retries)"
    return False, "unreachable retry state"


def ensure_assets(
    root: str | Path | None = None,
    only: str | Iterable[str] | None = None,
    proxy: str | None = None,
    hf_endpoint: str | None = None,
    check_only: bool = False,
) -> dict[str, Any]:
    """Ensure selected model/font assets exist and pass verification.

    Parameters:
        root: Project root containing ``models/`` and ``fonts/``. Defaults to
            ``Path(__file__).resolve().parents[1]``.
        only: Iterable or comma-separated string of group names from
            ``detector``, ``lama``, ``ocr``, ``fonts``. Defaults to all model
            groups (``detector,lama,ocr``), excluding fonts.
        proxy: Explicit proxy URL. Priority: argument > ``root/config.json``
            ``proxy`` field > ``HTTPS_PROXY`` environment variable.
        hf_endpoint: HuggingFace mirror origin (e.g. ``https://hf-mirror.com``).
            Defaults to ``HF_ENDPOINT`` environment variable, then
            ``https://huggingface.co``.
        check_only: If True, only inspect local files and never download.

    Returns:
        ``{"ok": bool, "assets": {group: {"present", "verified", "path", "detail", ...}}, ...}``
    """
    root_path = Path(root).expanduser().resolve() if root is not None else ROOT
    groups = _normalize_only(only)
    proxy_url, disable_env_proxy = _resolve_proxy(root_path, proxy)
    proxies = {"http": proxy_url, "https": proxy_url} if proxy_url else None

    endpoint = (
        hf_endpoint
        or os.environ.get("HF_ENDPOINT")
        or HF_ENDPOINT_DEFAULT
    ).strip().rstrip("/")

    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT})
    if disable_env_proxy:
        session.trust_env = False

    hash_cache: dict[str, tuple[int, int, str]] = {}
    assets: dict[str, Any] = {}
    overall_ok = True

    for group in groups:
        spec = MANIFEST[group]
        file_results: list[dict[str, Any]] = []
        for item in spec["files"]:
            rel_path = item["path"]
            dest = root_path / rel_path
            expected_size = item.get("size")
            expected_sha256 = item.get("sha256")

            present, verified, detail = _verify_existing(
                dest, expected_size, expected_sha256, hash_cache
            )

            if not verified and not check_only:
                url = _apply_hf_endpoint(item["url"], endpoint)
                print(f"[asset_fetch] fetching {rel_path} <- {url}", flush=True)
                ok, dl_detail = _download_with_retries(
                    session,
                    url,
                    dest,
                    expected_size,
                    expected_sha256,
                    proxies,
                    hash_cache,
                )
                if ok:
                    present, verified, verify_detail = _verify_existing(
                        dest, expected_size, expected_sha256, hash_cache
                    )
                    detail = f"{dl_detail}; {verify_detail}"
                else:
                    present = dest.is_file() and dest.stat().st_size > 0
                    verified = False
                    detail = dl_detail

            file_results.append(
                {
                    "path": str(dest),
                    "rel_path": rel_path,
                    "present": bool(present),
                    "verified": bool(verified),
                    "detail": detail,
                }
            )

        group_present = all(f["present"] for f in file_results)
        group_verified = all(f["verified"] for f in file_results)
        if not group_verified:
            overall_ok = False

        if len(file_results) == 1:
            group_path = file_results[0]["path"]
        else:
            group_path = os.path.commonpath([f["path"] for f in file_results])

        failed = [f for f in file_results if not f["verified"]]
        if not failed:
            group_detail = f"{len(file_results)}/{len(file_results)} file(s) verified"
        else:
            preview = "; ".join(
                f"{f['rel_path']}: {f['detail']}" for f in failed[:3]
            )
            more = f" (+{len(failed) - 3} more)" if len(failed) > 3 else ""
            group_detail = f"{len(failed)}/{len(file_results)} file(s) not OK: {preview}{more}"

        assets[group] = {
            "present": group_present,
            "verified": group_verified,
            "path": group_path,
            "detail": group_detail,
            "files": file_results,
        }

    session.close()
    return {
        "ok": overall_ok,
        "assets": assets,
        "root": str(root_path),
        "groups": groups,
        "check_only": bool(check_only),
        "proxy": proxy_url,
        "hf_endpoint": endpoint,
    }


def _configure_stdout() -> None:
    reconfigure = getattr(sys.stdout, "reconfigure", None)
    if callable(reconfigure):
        try:
            reconfigure(encoding="utf-8", errors="replace")
        except (OSError, ValueError):
            pass


def main(argv: list[str] | None = None) -> int:
    _configure_stdout()
    parser = argparse.ArgumentParser(
        prog="asset_fetch.py",
        description="Download or verify manga-toolkit models and optional fonts (stdlib + requests only).",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Only check local assets without downloading. Exit 0 if all selected pass, else 1.",
    )
    parser.add_argument(
        "--only",
        default=None,
        metavar="GROUPS",
        help=(
            "Comma-separated subset of detector,lama,ocr,fonts "
            "(default: detector,lama,ocr; fonts are not downloaded unless requested)."
        ),
    )
    parser.add_argument(
        "--proxy",
        default=None,
        metavar="URL",
        help="Proxy URL (overrides config.json 'proxy' and HTTPS_PROXY).",
    )
    parser.add_argument(
        "--hf-endpoint",
        default=None,
        metavar="URL",
        help="HuggingFace endpoint mirror, e.g. https://hf-mirror.com (also reads HF_ENDPOINT).",
    )
    args = parser.parse_args(argv)

    try:
        groups = _normalize_only(args.only)
    except ValueError as exc:
        parser.error(str(exc))
        return 2

    try:
        result = ensure_assets(
            root=ROOT,
            only=groups,
            proxy=args.proxy,
            hf_endpoint=args.hf_endpoint,
            check_only=args.check,
        )
    except KeyboardInterrupt:
        print("\n[asset_fetch] interrupted by user", file=sys.stderr)
        return 130

    mode_label = "只读检查" if args.check else "下载/校验"
    print(f"\n=== 模型与字体{mode_label}结果 (root: {result['root']}) ===")
    for group in result["groups"]:
        info = result["assets"][group]
        status = "OK" if info["verified"] else ("缺失" if not info["present"] else "未通过校验")
        print(f"  [{status}] {group}: {info['detail']}")
        if not info["verified"]:
            for f in info["files"]:
                if not f["verified"]:
                    print(f"      - {f['rel_path']} ({f['path']}): {f['detail']}")

    if result["ok"]:
        print("全部所选资产就绪并通过校验。")
        return 0

    if args.check:
        sel = ",".join(result["groups"])
        print(
            f"提示：部分资产缺失或未通过校验。去掉 --check 运行即可自动下载，"
            f"例如：python src/asset_fetch.py --only {sel}"
        )
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
