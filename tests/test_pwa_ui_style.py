"""
tests/test_pwa_ui_style.py
===========================
Static grep-based UI & offline asset verification for `app/`:
  1. No `border-radius` > 0, `backdrop-filter`, `box-shadow`, or CSS gradients in `app/` (excluding `vendor/`).
  2. All `CORE_ASSETS` in `app/sw.js` exist under `app/`.
  3. OFL font files and license files exist under `app/vendor/fonts/`.
"""

from __future__ import annotations

import pathlib
import re

_REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
_APP_DIR = _REPO_ROOT / "app"


def _iter_app_source_files() -> list[pathlib.Path]:
    files: list[pathlib.Path] = []
    for ext in ("*.css", "*.html", "*.js"):
        for p in _APP_DIR.rglob(ext):
            if "vendor" in p.parts:
                continue
            files.append(p)
    return sorted(files)


def test_no_glass_blur_shadow_gradients_or_nonzero_radius() -> None:
    radius_re = re.compile(r"border-radius\s*:\s*([^;}{]+)", re.IGNORECASE)
    forbidden_re = re.compile(
        r"(backdrop-filter|box-shadow|linear-gradient|radial-gradient|conic-gradient)",
        re.IGNORECASE,
    )

    for p in _iter_app_source_files():
        text = p.read_text(encoding="utf-8")
        bad = forbidden_re.findall(text)
        assert not bad, f"{p.relative_to(_REPO_ROOT)} contains forbidden flat-UI style(s): {bad}"

        for m in radius_re.finditer(text):
            val = m.group(1).strip().lower()
            assert val in ("0", "0px", "0rem", "0%"), (
                f"{p.relative_to(_REPO_ROOT)} has non-zero border-radius: {val!r}"
            )


def test_sw_core_assets_and_ofl_fonts_exist() -> None:
    sw_text = (_APP_DIR / "sw.js").read_text(encoding="utf-8")
    m = re.search(r"const\s+CORE_ASSETS\s*=\s*\[(.*?)\];", sw_text, re.DOTALL)
    assert m is not None, "CORE_ASSETS array not found in app/sw.js"

    assets = re.findall(r'"([^"]+)"', m.group(1))
    assert len(assets) >= 20
    for asset in assets:
        rel = asset[2:] if asset.startswith("./") else asset
        if rel == "":
            continue
        assert (_APP_DIR / rel).exists(), f"Missing precache asset in app/: {asset}"

    fonts_dir = _APP_DIR / "vendor" / "fonts"
    assert (fonts_dir / "LICENSE-bitter.txt").is_file()
    assert (fonts_dir / "LICENSE-ibm-plex-sans.txt").is_file()
