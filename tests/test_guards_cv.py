# -*- coding: utf-8 -*-
"""Heavy-dependency pixel-polarity and profile-rule guards.

Locally runs with the toolkit venv; in a lightweight CI environment without
cv2 / torch / onnxruntime it must report skipped, never a collection error.
"""
import pytest

cv2 = pytest.importorskip("cv2", reason="chapter_worker requires cv2")
np = pytest.importorskip("numpy")
pytest.importorskip("torch", reason="chapter_worker -> pipeline -> cleaner requires torch")
pytest.importorskip("onnxruntime", reason="chapter_worker -> pipeline requires onnxruntime")

import chapter_worker as cw  # noqa: E402


def _base_unit(**overrides):
    u = dict(
        uid="01_u0",
        kind="free",
        box=[100, 100, 180, 220],  # w=80, h=120 (not wide_label_h)
        jp="ああああ",  # len 4; with ocr_ids=[] ocr_score=1.0 (no stylized SFX skip)
        ocr_ids=[],
        white_text=False,
        stroke_white=False,
        ts=True,
        zh="啊",
        horizontal=False,
        is_title=False,
        mode_hint="auto",
    )
    u.update(overrides)
    return u


def test_black_panel_white_fix(tmp_path):
    # Black panel: median 0, dark (<50) ratio 0.80, bright (>180) ratio 0.20.
    img = np.zeros((400, 400), dtype=np.uint8)
    for x in range(104, 176, 16):
        img[104:216, x:x + 4] = 255  # vertical white glyph strokes
    sub = img[100:220, 100:180]
    assert np.median(sub) < 70
    assert (sub < 50).mean() >= 0.65
    assert (sub > 180).mean() >= 0.012
    cv2.imwrite(str(tmp_path / "01.png"), img)

    u = _base_unit(white_text=False, stroke_white=True, mode_hint="auto")
    tr = {"01": [u]}
    ov = {}
    stats = cw.post_fix(tr, tmp_path, ov, ocr={}, profile_d={})

    assert u["white_text"] is True
    assert u["stroke_white"] is False
    assert u["mode_hint"] == "lama_wide"
    assert u["horizontal"] is False
    assert stats["black_panel_white_fix"] == 1


def test_white_bubble_black_fix(tmp_path):
    # Pure white bubble background with sparse dark text (<28% dark pixels).
    img = np.full((400, 400), 250, dtype=np.uint8)
    img[120:180, 120:140] = 20  # dark glyph block, ~7.5% of the box
    sub = img[100:220, 100:180]
    assert np.median(sub) >= 234
    assert (sub > 235).mean() >= 0.60
    assert (sub < 130).mean() < 0.28
    cv2.imwrite(str(tmp_path / "01.png"), img)

    u = _base_unit(kind="bubble", white_text=True, stroke_white=True, mode_hint="white_text")
    stats = cw.post_fix({"01": [u]}, tmp_path, {}, ocr={}, profile_d={})

    assert u["white_text"] is False
    assert u["stroke_white"] is False
    assert u["mode_hint"] == "black_text"
    assert stats["white_bubble_black_fix"] == 1


def test_midtone_background_does_not_flip_polarity(tmp_path):
    img = np.full((400, 400), 120, dtype=np.uint8)
    cv2.imwrite(str(tmp_path / "01.png"), img)

    u = _base_unit(white_text=False, mode_hint="auto")
    stats = cw.post_fix({"01": [u]}, tmp_path, {}, ocr=None, profile_d=None)
    assert u["white_text"] is False
    assert "black_panel_white_fix" not in stats


def test_post_fix_integrates_profile_rules(tmp_path):
    img = np.full((400, 400), 240, dtype=np.uint8)
    cv2.imwrite(str(tmp_path / "01.png"), img)
    u = _base_unit(jp="猫です", zh="猫です", kind="bubble")
    rules = [{
        "jp_contains_all": ["猫"],
        "if_zh_endswith": "です",
        "strip_suffix": "です",
    }]
    stats = cw.post_fix(
        {"01": [u]}, tmp_path, {}, profile_d={"zh_replace_rules": rules}
    )
    assert u["zh"] == "猫"
    assert stats["profile_rule_fix"] == 1


# ---------------- apply_profile_rules unit tests ----------------

def test_apply_profile_rules_jp_contains_all_and_replace():
    rules = [
        {
            "jp_contains_all": ["猫", "犬"],
            "zh_replace": [["猫狗", "猫犬"], ["の", "的"]],
        }
    ]
    # Only one of two jp_contains_all terms present -> no match.
    assert cw.apply_profile_rules({"jp": "猫だけ"}, "猫の", rules) == ("猫の", False)
    # All terms present -> replacements applied in order ("猫狗の" -> "猫犬の" -> "猫犬的").
    new_zh, hit = cw.apply_profile_rules({"jp": "犬と猫"}, "猫狗の", rules)
    assert hit is True
    assert new_zh == "猫犬的"


def test_apply_profile_rules_conditions_and_suffix():
    rules = [{
        "jp_contains_all": ["テスト"],
        "if_zh_contains": "前缀",
        "if_zh_endswith": "后缀",
        "strip_suffix": "后缀",
        "zh_replace": [["前缀", "新前缀"]],
    }]
    # Both zh conditions satisfied, replacement happens before suffix stripping.
    assert cw.apply_profile_rules(
        {"jp": "これはテストです"}, "前缀文本后缀", rules
    ) == ("新前缀文本", True)
    # Missing if_zh_contains -> rule skipped completely.
    assert cw.apply_profile_rules(
        {"jp": "テスト"}, "普通文本后缀", rules
    ) == ("普通文本后缀", False)
    # Wrong ending -> skipped.
    assert cw.apply_profile_rules(
        {"jp": "テスト"}, "前缀文本结尾", rules
    ) == ("前缀文本结尾", False)


def test_apply_profile_rules_never_strips_to_empty_or_mutates_unmatched():
    # len(new_zh) == len(suf): strip_suffix is guarded so nothing changes -> (zh, False).
    rules = [{"strip_suffix": "です"}]
    assert cw.apply_profile_rules({"jp": "x"}, "です", rules) == ("です", False)
    # Non-dict rule and None rules are safely ignored.
    assert cw.apply_profile_rules({"jp": "x"}, "你好", [None, "bad"]) == ("你好", False)
    assert cw.apply_profile_rules({"jp": "x"}, "你好", None) == ("你好", False)
