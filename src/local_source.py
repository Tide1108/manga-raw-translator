# -*- coding: utf-8 -*-
"""Local source-image intake (folders and ZIP/CBZ archives) — never downloads from the network.

All accepted pages are materialized into a clean folder as equal-width numeric PNG stems
(``01.png`` ... or ``001.png`` when >99 pages) so detection, OCR, grouping, cleaning,
and PDF assembly share a consistent lexicographic == numeric page order.
"""
import os
import re
import shutil
import zipfile
from pathlib import Path

from PIL import Image

import bootstrap
import strip_slicer

IMG_EXTS = ('.png', '.jpg', '.jpeg', '.webp', '.bmp')


def _natural_key(s):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r'(\d+)', str(s))]


def ch_dir_key(ch_label):
    return str(ch_label).strip().replace('.', '_')


def list_images(folder):
    folder = Path(folder)
    if not folder.is_dir():
        return []
    out = [p for p in folder.iterdir()
           if p.is_file() and p.suffix.lower() in IMG_EXTS and not p.name.startswith(('.', '_'))]
    return sorted(out, key=lambda p: _natural_key(p.name))


def _zip_member_name(name):
    try:
        raw = name.encode('cp437')
        for enc in ('cp932', 'gbk'):
            try:
                return raw.decode(enc)
            except UnicodeDecodeError:
                continue
    except UnicodeEncodeError:
        pass
    return name


def extract_archive(archive_path, extract_dir):
    """Extract image files from a .zip/.cbz (flattening subfolders and repairing CJK names)."""
    archive_path = Path(archive_path)
    extract_dir = Path(extract_dir)
    extract_dir.mkdir(parents=True, exist_ok=True)
    extracted = []
    with zipfile.ZipFile(archive_path) as zf:
        infos = [i for i in zf.infolist() if not i.is_dir()]
        infos.sort(key=lambda i: _natural_key(_zip_member_name(i.filename)))
        for info in infos:
            name = _zip_member_name(info.filename).replace('\\', '/')
            if '/__MACOSX/' in f'/{name}' or name.startswith('__MACOSX/'):
                continue
            base = Path(name).name
            if not base or base.startswith('.') or Path(base).suffix.lower() not in IMG_EXTS:
                continue
            dest = extract_dir / f'_z_{len(extracted) + 1:05d}{Path(base).suffix.lower()}'
            with zf.open(info) as src_f, open(dest, 'wb') as out_f:
                shutil.copyfileobj(src_f, out_f)
            extracted.append(dest)
    return sorted(extracted, key=lambda p: p.name)


def _collect_files(src_path):
    """Return (sorted_image_files, temp_dir_to_cleanup_or_None)."""
    src_path = Path(src_path)
    if src_path.is_file() and src_path.suffix.lower() in ('.zip', '.cbz'):
        tmp = src_path.parent / f'.unpacked_{src_path.stem}_{os.getpid()}'
        if tmp.exists():
            shutil.rmtree(tmp, ignore_errors=True)
        return extract_archive(src_path, tmp), tmp
    if not src_path.is_dir():
        raise FileNotFoundError(f'本地原图目录或压缩包不存在：{src_path}')
    files = list_images(src_path)
    if not files:
        best_imgs = []
        for d in sorted([d for d in src_path.iterdir() if d.is_dir()], key=lambda d: _natural_key(d.name)):
            imgs = list_images(d)
            if len(imgs) > len(best_imgs):
                best_imgs = imgs
        files = best_imgs
    return files, None


def normalize_pages(src_path, out_dir, auto_slice=True, target_h=1600):
    """Materialize pages from src_path (dir or zip) into out_dir as NN.png. Idempotent."""
    out_dir = Path(out_dir)
    files, tmp_dir = _collect_files(src_path)
    slice_tmp_dir = None
    try:
        if auto_slice and files:
            import tempfile
            out_dir.parent.mkdir(parents=True, exist_ok=True)
            slice_tmp_dir = Path(tempfile.mkdtemp(prefix=f'.slices_{out_dir.name}_', dir=str(out_dir.parent)))
            files = strip_slicer.expand_strip_images(files, slice_tmp_dir, target_h=target_h)
        if not files:
            raise RuntimeError(f'目录/压缩包内没有找到图片：{src_path}')
        width = 2 if len(files) <= 99 else 3
        expected_names = [f'{i:0{width}d}.png' for i in range(1, len(files) + 1)]

        in_place = (files[0].parent.resolve() == out_dir.resolve())
        if in_place and [f.name for f in files] == expected_names:
            return dict(src=str(out_dir.resolve()), pages=len(files))

        staging = out_dir.parent / f'.staging_{out_dir.name}_{os.getpid()}'
        if staging.exists():
            shutil.rmtree(staging, ignore_errors=True)
        staging.mkdir(parents=True, exist_ok=True)
        for i, f in enumerate(files, 1):
            dest = staging / expected_names[i - 1]
            if f.suffix.lower() == '.png':
                try:
                    os.link(f, dest)
                except OSError:
                    shutil.copy2(f, dest)
            else:
                with Image.open(f) as im:
                    im.convert('RGB').save(dest, format='PNG')

        out_dir.mkdir(parents=True, exist_ok=True)
        for old in list(out_dir.iterdir()):
            if old.suffix.lower() in IMG_EXTS:
                old.unlink()
        for staged in sorted(staging.iterdir()):
            shutil.move(str(staged), str(out_dir / staged.name))
        shutil.rmtree(staging, ignore_errors=True)
        return dict(src=str(out_dir.resolve()), pages=len(expected_names))
    finally:
        if tmp_dir is not None:
            shutil.rmtree(tmp_dir, ignore_errors=True)
        if slice_tmp_dir is not None:
            shutil.rmtree(slice_tmp_dir, ignore_errors=True)


def ensure_local_chapter(work, ch_label, src_arg=None, sources_dir=None, dest_dir=None, auto_slice=True):
    """Resolve raw pages for (work, ch_label) from explicit src_arg or conventional sources/ layout.

    Conventional lookup when src_arg is omitted:
      <sources_dir>/<work>/ch<label>/  (also underscore form for decimals)
      <sources_dir>/<work>/ch<label>.zip (or .cbz)
    """
    cfg = bootstrap.load_config()
    sources_dir = Path(sources_dir or bootstrap.resolve_root_path(cfg.get('sources_dir', 'sources')))
    work_dir = sources_dir / str(work)
    label = str(ch_label).strip()
    key = ch_dir_key(label)
    target_dir = Path(dest_dir) if dest_dir else work_dir / f'ch{key}'

    if src_arg:
        return normalize_pages(src_arg, target_dir, auto_slice=auto_slice)['src']

    candidates = []
    for name in dict.fromkeys(n for n in (f'ch{key}', f'ch{label}') if n):
        d = work_dir / name
        if list_images(d):
            candidates.append(d)
        for ext in ('.zip', '.cbz'):
            z = work_dir / f'{name}{ext}'
            if z.is_file():
                candidates.append(z)
    if not candidates:
        raise FileNotFoundError(
            f'未找到第 {label} 话本地原图。请将单页图片或长条图放入 {target_dir}，'
            f'或放置压缩包 {target_dir.with_suffix(".zip")}，或用 --src 显式指定本地目录/zip。'
        )
    return normalize_pages(candidates[0], target_dir, auto_slice=auto_slice)['src']
