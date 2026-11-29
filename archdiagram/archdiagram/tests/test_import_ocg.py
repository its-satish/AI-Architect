"""User report 2026-11-23 (OCG-Net spec): free `text` lines became unlinked one-box modules, and
same-colour neighbours of a bracket were split off. Now: text -> module notes, neighbours join."""
from pathlib import Path

from archdiag.builder import build
from archdiag.importer import convert
from archdiag.parser import parse
from archdiag.render import figure_svg
from archdiag.shapes import SHAPES
from archdiag.styles import Settings
from archdiag.views import is_formula

ROOT = Path(__file__).parent.parent
OCG = (ROOT / "prompt" / "OCG.txt").read_text(encoding="utf-8")


def _mods(text):
    return parse(text, set(SHAPES)).modules


def test_ocg_converts_without_warnings_and_complete():
    r = convert(OCG)
    for lv in ("default", "medium", "small"):
        assert r["lint"][lv] == [], (lv, r["lint"][lv])
    c = r["check"]
    assert not c["problems"], c["problems"]
    assert c["elements"][0] == c["elements"][1] and c["texts"][0] == c["texts"][1]


def test_ocg_modules_follow_brackets_panels_and_colours():
    mods = _mods(convert(OCG, levels=("default",))["default"])
    assert list(mods) == ["input_image", "swin_t_fine", "c0_field_of_view", "c1_learnable", "tkca",
                          "classification", "loss"]
    assert {"gapB", "g32"} <= set(mods["swin_t_fine"].components)            # same colour, linked
    assert {"tauK", "tauQ"} <= set(mods["c1_learnable"].components)


def test_text_lines_become_notes_of_their_module():
    mods = _mods(convert(OCG, levels=("default",))["default"])
    assert mods["input_image"].notes[0].startswith("train: RandomResizedCrop 224")
    assert "batch 32" in mods["input_image"].notes                            # '   |   ' splits parts
    assert mods["swin_t_fine"].notes[0].startswith("backbone: torchvision swin_t")
    assert any("J^{(k" in x for x in mods["c1_learnable"].notes)
    assert mods["tkca"].notes[0] == "TKCA - Tensor-Kernel Cross-Scale Attention"
    assert any("initialised 0" in x for x in mods["tkca"].notes)              # text after text follows it
    for lv in ("medium", "small"):                                           # compact levels: no free text
        assert "note:" not in convert(OCG, levels=(lv,))[lv]


def test_module_notes_draw_wrap_and_hide_formulas():
    text = convert(OCG, levels=("default",))["default"]
    d = build(parse(text, set(SHAPES)), Settings.from_dict({"mode": "module"}), text)
    fig = next(f for f in d.figures if f.id == "module-input_image")
    g = fig.groups[0]
    assert g.note_lines and g.note_h > 0 and g.w <= fig.width
    assert "HorizontalFlip p = 0.5" in " ".join(g.note_lines)                 # a setting, not a formula
    assert "batch 32" in figure_svg(fig, Settings())
    c1 = next(f for f in d.figures if f.id == "module-c1_learnable").groups[0]
    assert c1.notes == []                                                    # all formulas: hidden by default
    tk = next(f for f in d.figures if f.id == "module-tkca").groups[0]
    assert tk.notes[0].startswith("TKCA") and not any("A^h" in x for x in tk.notes)
    d2 = build(parse(text, set(SHAPES)), Settings.from_dict({"mode": "module", "equations": True}), text)
    c1b = next(f for f in d2.figures if f.id == "module-c1_learnable").groups[0]
    assert len(c1b.notes) == 4


def test_settings_inside_long_lines_are_not_formulas():
    assert not is_formula("train: RandomResizedCrop 224 (scale 0.7-1.0) + HorizontalFlip p = 0.5")
    assert not is_formula("H = 4, d$_h$ = 64") and not is_formula("lr = 1e-4")
    assert is_formula("x = 3 + y") and is_formula("L = Dice(p, y) + CE(p, y)")
    assert is_formula(r"$\tau$ = (s, $\xi$, valid) per token, 3m = 48 numbers")
