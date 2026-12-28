# -*- coding: utf-8 -*-
"""Pure/offline tests. Must pass without torch, onnxruntime, transformers or cv2."""
import hashlib
import os
import socket
import urllib.request
import zipfile
from pathlib import Path

import pytest
from fastapi import HTTPException
from PIL import Image

import batch
import local_source
import review_server
import v8_tokenize
from v8_tokenize import segment_units

ROOT = Path(__file__).resolve().parents[1]


def _save_img(path, color=(120, 30, 200), size=(40, 60), fmt=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    im = Image.new("RGB", size, color)
    im.save(path, format=fmt)
    return path


def _top_color(path):
    with Image.open(path) as im:
        return im.convert("RGB").getpixel((2, 2))


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _assert_color_close(actual, expected, tol=8):
    assert all(abs(a - b) <= tol for a, b in zip(actual, expected)), (actual, expected)


# ---------------- v8_tokenize.segment_units ----------------

def test_segment_units_particles_attach_to_preceding_word():
    toks = segment_units("我的书掉了")
    assert toks == ["我的", "书", "掉了"]
    for tok in toks:
        assert tok[0] not in v8_tokenize.ATTACH_PARTICLES


@pytest.mark.parametrize(
    "text",
    ["真的吗？", "我们走吧", "他笑了", "好看的书"],
)
def test_segment_units_no_standalone_particle_units(text):
    toks = segment_units(text)
    assert "".join(toks) == text
    for tok in toks:
        core = tok.rstrip("，。？！、：；”’」』〉）")
        assert core not in v8_tokenize.ATTACH_PARTICLES


def test_segment_units_double_quotes_glue_to_outer_units():
    assert segment_units("“你好世界”") == ["“你好", "世界”"]
    assert segment_units("“你好，世界！”") == ["“你好，", "世界！”"]


def test_segment_units_ellipsis_and_dash_runs_merge():
    ell = segment_units("等等……")
    assert ell == ["等等", "……"]
    assert segment_units("……然后呢") == ["……", "然后呢"]

    dash = segment_units("他说——不")
    assert "".join(dash) == "他说——不"
    assert "——" in dash
    assert "—" not in dash  # never split a double-dash run


def test_segment_units_punctuation_attaches_and_preserves_text():
    toks = segment_units("你好，世界！")
    assert "".join(toks) == "你好，世界！"
    assert toks == ["你好，", "世界！"]


# ---------------- typeset-free pure helpers: ch_dir_key ----------------

@pytest.mark.parametrize(
    "label,expected",
    [("1", "1"), (" 12 ", "12"), ("1.5", "1_5"), ("10.25", "10_25")],
)
def test_ch_dir_key(label, expected):
    assert local_source.ch_dir_key(label) == expected


# ---------------- local_source.normalize_pages ----------------

def test_normalize_pages_natural_sort_png_and_width(tmp_path):
    src = tmp_path / "raw"
    # Deliberately mixed numeric names, extensions and non-image noise.
    c1 = (240, 10, 10)
    c2 = (10, 240, 10)
    c10 = (10, 10, 240)
    c20 = (240, 240, 10)
    _save_img(src / "10.png", c10, fmt="PNG")
    _save_img(src / "2.jpg", c2, size=(32, 48), fmt="JPEG")
    _save_img(src / "1.png", c1, fmt="PNG")
    _save_img(src / "20.jpg", c20, size=(32, 48), fmt="JPEG")
    (src / "notes.txt").write_text("not an image", encoding="utf-8")
    (src / "_draft.png").write_bytes(b"ignored underscore file")

    before = {p.name: _sha256(p) for p in src.iterdir() if p.is_file()}
    out = tmp_path / "normalized"
    info = local_source.normalize_pages(src, out)

    assert info["pages"] == 4
    assert Path(info["src"]) == out.resolve()
    names = sorted(p.name for p in out.iterdir())
    assert names == ["01.png", "02.png", "03.png", "04.png"]
    # Page 1 comes from 1.png (not 10.png), page 2 from 2.jpg, etc.
    assert _top_color(out / "01.png") == c1
    _assert_color_close(_top_color(out / "02.png"), c2)
    assert _top_color(out / "03.png") == c10
    _assert_color_close(_top_color(out / "04.png"), c20)
    with Image.open(out / "02.png") as im:
        assert im.format == "PNG"

    after = {p.name: _sha256(p) for p in src.iterdir() if p.is_file()}
    assert after == before, "source images must never be modified"


def test_normalize_pages_cjk_names_and_subfolder_fallback(tmp_path):
    # Root has only a non-image readme -> picks largest image subfolder.
    root = tmp_path / "wrapper"
    (root / "readme.txt").parent.mkdir(parents=True)
    (root / "readme.txt").write_text("x", encoding="utf-8")
    sub = root / "chapter"
    _save_img(sub / "第10頁.jpg", (10, 10, 240), size=(30, 40), fmt="JPEG")
    _save_img(sub / "第2頁.jpg", (10, 200, 10), size=(30, 40), fmt="JPEG")
    _save_img(sub / "第１頁.jpg", (240, 10, 10), size=(30, 40), fmt="JPEG")

    out = tmp_path / "out_sub"
    info = local_source.normalize_pages(root, out)
    assert info["pages"] == 3
    assert sorted(p.name for p in out.iterdir()) == ["01.png", "02.png", "03.png"]
    assert _top_color(out / "01.png")[0] > 230 and _top_color(out / "01.png")[2] < 30
    assert _top_color(out / "02.png")[1] > 190
    assert _top_color(out / "03.png")[2] > 230


def test_normalize_pages_idempotent_and_cleans_stale_images(tmp_path):
    src = tmp_path / "raw_idem"
    for i in (3, 1, 2):
        _save_img(src / f"{i}.png", (i * 50, 20, 30), size=(16, 20), fmt="PNG")
    hashes_before = {p.name: _sha256(p) for p in src.iterdir()}

    out = tmp_path / "out_idem"
    first = local_source.normalize_pages(src, out)
    # Plant stale image and a non-image marker before the second run.
    _save_img(out / "99_stale.jpg", (1, 2, 3), fmt="JPEG")
    (out / "keep.txt").write_text("keep me", encoding="utf-8")

    second = local_source.normalize_pages(src, out)
    assert second == first == {"src": str(out.resolve()), "pages": 3}
    assert sorted(p.name for p in out.iterdir()) == ["01.png", "02.png", "03.png", "keep.txt"]
    assert _top_color(out / "01.png") == (50, 20, 30)
    assert _top_color(out / "03.png") == (150, 20, 30)
    assert {p.name: _sha256(p) for p in src.iterdir()} == hashes_before
    # Staging directories must be cleaned up.
    assert not list(tmp_path.glob(".staging_*"))


def test_normalize_pages_width_three_for_105_pages(tmp_path):
    src = tmp_path / "raw_105"
    src.mkdir()
    for i in range(1, 106):
        _save_img(src / f"p{i}.png", (i % 256, 0, 0), size=(8, 8), fmt="PNG")
    out = tmp_path / "out_105"
    info = local_source.normalize_pages(src, out)
    assert info["pages"] == 105
    pngs = sorted(out.glob("*.png"))
    assert len(pngs) == 105
    assert pngs[0].name == "001.png" and pngs[-1].name == "105.png"
    assert _top_color(out / "001.png")[0] == 1
    assert _top_color(out / "010.png")[0] == 10
    assert _top_color(out / "100.png")[0] == 100
    assert _top_color(out / "105.png")[0] == 105


def test_normalize_pages_zip_flattens_and_skips_macosx(tmp_path):
    zip_path = tmp_path / "ch2.zip"
    c1, c2, c10 = (250, 0, 0), (0, 250, 0), (0, 0, 250)

    def png_bytes(color):
        import io
        buf = io.BytesIO()
        Image.new("RGB", (24, 30), color).save(buf, format="PNG")
        return buf.getvalue()

    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("ch2/10.png", png_bytes(c10))
        zf.writestr("ch2/2.png", png_bytes(c2))
        zf.writestr("ch2/1.png", png_bytes(c1))
        zf.writestr("ch2/nested/notes.txt", b"ignore")
        zf.writestr("__MACOSX/ch2/._1.png", b"mac junk")
        zf.writestr("__MACOSX/._2.png", b"mac junk")
        zf.writestr("ch2/.DS_Store", b"junk")
        zf.writestr("ch2/", b"")

    zip_hash = _sha256(zip_path)
    out = tmp_path / "out_zip"
    info = local_source.normalize_pages(zip_path, out)
    assert info["pages"] == 3
    assert sorted(p.name for p in out.iterdir()) == ["01.png", "02.png", "03.png"]
    assert _top_color(out / "01.png") == c1
    assert _top_color(out / "02.png") == c2
    assert _top_color(out / "03.png") == c10
    assert _sha256(zip_path) == zip_hash
    assert not list(tmp_path.glob(".unpacked_*"))


def test_normalize_pages_missing_or_empty_raises(tmp_path):
    with pytest.raises(FileNotFoundError, match="不存在"):
        local_source.normalize_pages(tmp_path / "missing", tmp_path / "out_a")
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(RuntimeError, match="没有找到图片"):
        local_source.normalize_pages(empty, tmp_path / "out_b")


# ---------------- local_source.ensure_local_chapter ----------------

def test_ensure_local_chapter_explicit_and_conventional_folder(tmp_path, monkeypatch):
    # Offline guard: any attempt to open a network socket fails the test.
    def _no_network(*args, **kwargs):
        raise AssertionError("network access attempted")

    monkeypatch.setattr(socket, "create_connection", _no_network)
    monkeypatch.setattr(socket, "socket", _no_network)
    monkeypatch.setattr(urllib.request, "urlopen", _no_network)

    sources = tmp_path / "sources"
    # Decimal chapter uses underscore directory key ch1_5.
    raw = sources / "demo" / "ch1_5"
    _save_img(raw / "2.jpg", (0, 200, 0), size=(20, 30), fmt="JPEG")
    _save_img(raw / "1.jpg", (200, 0, 0), size=(20, 30), fmt="JPEG")

    dest = tmp_path / "dest_folder"
    got = local_source.ensure_local_chapter(
        "demo", "1.5", sources_dir=sources, dest_dir=dest
    )
    assert Path(got) == dest.resolve()
    assert sorted(p.name for p in dest.iterdir()) == ["01.png", "02.png"]
    assert _top_color(dest / "01.png")[0] == 200

    # Explicit src_arg takes precedence over conventional lookup.
    explicit = tmp_path / "explicit_src"
    _save_img(explicit / "9.png", (9, 9, 9), size=(20, 30), fmt="PNG")
    dest2 = tmp_path / "dest_explicit"
    got2 = local_source.ensure_local_chapter(
        "demo", "1.5", src_arg=explicit, sources_dir=sources, dest_dir=dest2
    )
    assert Path(got2) == dest2.resolve()
    assert [p.name for p in dest2.glob("*.png")] == ["01.png"]


def test_ensure_local_chapter_conventional_zip(tmp_path):
    sources = tmp_path / "sources_zip"
    zpath = sources / "demo" / "ch3.zip"
    zpath.parent.mkdir(parents=True)
    with zipfile.ZipFile(zpath, "w") as zf:
        import io
        for name, color in [("top/2.png", (20, 200, 0)), ("top/1.png", (200, 20, 0))]:
            buf = io.BytesIO()
            Image.new("RGB", (16, 16), color).save(buf, format="PNG")
            zf.writestr(name, buf.getvalue())

    dest = tmp_path / "out_zip_ch"
    got = local_source.ensure_local_chapter(
        "demo", 3, sources_dir=sources, dest_dir=dest
    )
    assert Path(got) == dest.resolve()
    assert sorted(p.name for p in dest.iterdir()) == ["01.png", "02.png"]


def test_ensure_local_chapter_missing_raises_chinese_file_not_found(tmp_path):
    with pytest.raises(FileNotFoundError) as exc_info:
        local_source.ensure_local_chapter(
            "nonexistent_work",
            7,
            sources_dir=tmp_path / "sources",
            dest_dir=tmp_path / "dest",
        )
    msg = str(exc_info.value)
    assert "未找到第 7 话本地原图" in msg
    assert "--src" in msg
    assert not (tmp_path / "dest").exists()


# ---------------- review_server pure helpers ----------------

def test_review_server_ensure_under_root_accepts_internal(tmp_path):
    inner = os.path.join(str(ROOT), "profiles", "..", "src", "local_source.py")
    got = review_server.ensure_under_root(inner)
    assert os.path.isabs(got)
    assert got == os.path.normpath(os.path.abspath(inner))


@pytest.mark.parametrize("escape_kind", ["parent", "sibling_prefix"])
def test_review_server_ensure_under_root_rejects_escape(escape_kind):
    if escape_kind == "parent":
        target = os.path.join(str(ROOT), "..", "escape.png")
    else:
        target = str(ROOT) + "_evil" + os.sep + "escape.png"
    with pytest.raises(HTTPException) as exc_info:
        review_server.ensure_under_root(target)
    assert exc_info.value.status_code == 403


def test_review_server_masked_config_hides_full_key():
    secret = "sk-supersecret-1234567890abcdef"
    cfg = {
        "api_key": secret,
        "model": "test-model",
        "vision_enabled": False,
    }
    masked = review_server.masked_config(cfg)
    assert "****" in masked["api_key"]
    assert masked["api_key"] != secret
    assert secret not in str(masked)
    assert masked["api_key"] == secret[:6] + "****"
    assert masked["has_api_key"] is True
    assert masked["model"] == "test-model"
    assert masked["vision_enabled"] is False
    assert masked["translator_default"] == "text_api"
    # Input dict is not mutated.
    assert cfg["api_key"] == secret

    empty = review_server.masked_config({})
    assert empty["api_key"] == ""
    assert empty["has_api_key"] is False


@pytest.mark.parametrize("key", ["work_1-A", "abc", "0"])
def test_review_server_check_key_valid(key):
    assert review_server.check_key(key) == key


@pytest.mark.parametrize("key", ["", None, "../etc", "a/b", "has space", "a.b"])
def test_review_server_check_key_invalid(key):
    with pytest.raises(HTTPException) as exc_info:
        review_server.check_key(key)
    assert exc_info.value.status_code == 400


# ---------------- batch pure helpers ----------------

@pytest.mark.parametrize(
    "stem,expected",
    [
        ("ch12", "12"),
        ("CH3_5", "3.5"),
        ("ch12.5", "12.5"),
        ("10", "10"),
        ("1.25", "1.25"),
        ("ch1a", None),
        ("ch1_2_3", None),
        ("chapter3", None),
        ("foo", None),
    ],
)
def test_batch_label_from_name(stem, expected):
    assert batch.label_from_name(stem) == expected


def test_batch_discover_labels_numeric_order_and_skips_empty_dirs(tmp_path):
    assert batch.discover_labels(tmp_path / "does_not_exist") == []

    root = tmp_path / "src_root"
    for name in ("ch10", "ch2", "chEmpty"):
        d = root / name
        d.mkdir(parents=True)
        if name != "chEmpty":
            _save_img(d / "01.png", (10, 20, 30), size=(8, 8), fmt="PNG")
    # Zip label discovery only inspects the filename, not archive contents.
    (root / "ch2_5.zip").write_bytes(b"PK placeholder")
    (root / "ch10.cbz").write_bytes(b"duplicate label")
    (root / "unrelated.txt").write_text("x", encoding="utf-8")

    assert batch.discover_labels(root) == ["2", "2.5", "10"]
