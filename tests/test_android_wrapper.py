"""
tests/test_android_wrapper.py
============================
Static verification for the Capacitor Android wrapper (`android-app/`),
GitHub Actions workflow (`.github/workflows/android-apk.yml`), and
ORT-web WASM settings in `app/js/app.js`.
"""

from __future__ import annotations

import json
import pathlib
import subprocess

_REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent


def test_capacitor_config_and_wasm_settings() -> None:
    cap_cfg = json.loads((_REPO_ROOT / "android-app" / "capacitor.config.json").read_text(encoding="utf-8"))
    assert cap_cfg["appName"] == "Basira AI"
    assert cap_cfg["appId"] == "org.basira.ai"
    assert cap_cfg["webDir"] == "www"
    assert cap_cfg["backgroundColor"] == "#F7F1E3"
    assert cap_cfg["server"]["androidScheme"] == "https"

    app_js = (_REPO_ROOT / "app" / "js" / "app.js").read_text(encoding="utf-8")
    assert 'new URL("./vendor/ort/", document.baseURI).href' in app_js
    assert "window.ort.env.wasm.numThreads = 1;" in app_js
    assert "window.Capacitor" in app_js


def test_android_workflow_and_docs_present() -> None:
    wf = (_REPO_ROOT / ".github" / "workflows" / "android-apk.yml").read_text(encoding="utf-8")
    assert "workflow_dispatch:" in wf
    assert 'java-version: "17"' in wf
    assert "npx cap sync android" in wf
    assert "assembleDebug" in wf
    assert "basira-ai-debug-apk" in wf
    assert "contents: write" in wf
    assert "apk-latest" in wf
    assert "basira-ai.apk" in wf
    assert "--clobber" in wf

    doc = (_REPO_ROOT / "docs" / "ANDROID_BUILD.md").read_text(encoding="utf-8")
    assert "basira-ai-debug-apk" in doc
    assert "Run workflow" in doc


def test_prepare_www_copies_pwa_assets_without_altering_app(tmp_path: pathlib.Path) -> None:
    proc = subprocess.run(
        ["node", str(_REPO_ROOT / "android-app" / "scripts" / "prepare_www.mjs")],
        cwd=str(_REPO_ROOT / "android-app"),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "[OK] Copied app/ -> android-app/www/" in proc.stdout
    www_dir = _REPO_ROOT / "android-app" / "www"
    assert (www_dir / "vendor" / "ort" / "ort-wasm-simd-threaded.wasm").is_file()
    assert (www_dir / "vendor" / "opencv" / "opencv.js").is_file()
    assert len(list((www_dir / "model").glob("*.onnx"))) >= 1
