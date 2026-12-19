/**
 * android-app/scripts/configure_android.mjs
 * =========================================
 * Configures the generated Capacitor Android project:
 *   1. AndroidManifest.xml: portrait orientation, CAMERA permission, removes INTERNET permission.
 *   2. res/values/colors.xml & styles.xml: ivory (#F7F1E3) + deep teal (#0E4D4A) theme.
 *   3. Launcher icons: copies/resizes app/icons/icon-512.png into mipmap-* folders.
 *   4. Verifies ORT-web WASM + ONNX assets exist in android/app/src/main/assets/public/.
 */

import { execFileSync } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const ANDROID_APP_DIR = path.resolve(__dirname, "..");
const REPO_ROOT = path.resolve(ANDROID_APP_DIR, "..");
const ANDROID_DIR = path.join(ANDROID_APP_DIR, "android");
const MAIN_DIR = path.join(ANDROID_DIR, "app", "src", "main");

if (!fs.existsSync(MAIN_DIR)) {
  throw new Error(`Capacitor Android directory not found: ${MAIN_DIR}. Run 'npx cap add android' first.`);
}

// 1. Patch AndroidManifest.xml
const manifestPath = path.join(MAIN_DIR, "AndroidManifest.xml");
let manifest = fs.readFileSync(manifestPath, "utf8");

// Remove INTERNET permission (offline-only app)
manifest = manifest.replace(
  /<uses-permission\s+android:name="android\.permission\.INTERNET"\s*\/>\s*/g,
  ""
);

// Add CAMERA permission + optional camera hardware feature if not already present
if (!manifest.includes("android.permission.CAMERA")) {
  manifest = manifest.replace(
    "<application",
    '<uses-permission android:name="android.permission.CAMERA" />\n    <uses-feature android:name="android.hardware.camera" android:required="false" />\n\n    <application'
  );
}

// Lock MainActivity to portrait
if (!manifest.includes("android:screenOrientation=")) {
  manifest = manifest.replace(
    "<activity",
    '<activity\n            android:screenOrientation="portrait"'
  );
} else {
  manifest = manifest.replace(
    /android:screenOrientation="[^"]*"/,
    'android:screenOrientation="portrait"'
  );
}

fs.writeFileSync(manifestPath, manifest, "utf8");
console.log("[OK] Patched AndroidManifest.xml (portrait, CAMERA, no INTERNET)");

// 2. Write ivory/teal theme colors & styles
const valuesDir = path.join(MAIN_DIR, "res", "values");
fs.mkdirSync(valuesDir, { recursive: true });
fs.writeFileSync(
  path.join(valuesDir, "colors.xml"),
  `<?xml version="1.0" encoding="utf-8"?>
<resources>
    <color name="colorPrimary">#0E4D4A</color>
    <color name="colorPrimaryDark">#0A3A38</color>
    <color name="colorAccent">#F2694B</color>
    <color name="basiraIvory">#F7F1E3</color>
</resources>
`,
  "utf8"
);

const stylesPath = path.join(valuesDir, "styles.xml");
if (fs.existsSync(stylesPath)) {
  let styles = fs.readFileSync(stylesPath, "utf8");
  if (!styles.includes("android:windowBackground")) {
    styles = styles.replace(
      "</style>",
      '        <item name="android:windowBackground">@color/basiraIvory</item>\n        <item name="android:statusBarColor">@color/colorPrimaryDark</item>\n    </style>'
    );
    fs.writeFileSync(stylesPath, styles, "utf8");
  }
}
console.log("[OK] Configured ivory (#F7F1E3) & deep teal (#0E4D4A) Android theme");

// 3. Generate mipmap launcher icons from app/icons/icon-512.png
const srcIcon512 = path.join(REPO_ROOT, "app", "icons", "icon-512.png");
const srcIconMask = path.join(REPO_ROOT, "app", "icons", "icon-512-maskable.png");
if (fs.existsSync(srcIcon512)) {
  try {
    execFileSync("python3", [
      "-c",
      `
import pathlib, sys
from PIL import Image
res_dir = pathlib.Path(sys.argv[1])
im = Image.open(sys.argv[2]).convert("RGBA")
im_mask = Image.open(sys.argv[3]).convert("RGBA") if pathlib.Path(sys.argv[3]).exists() else im
sizes = {"mdpi": 48, "hdpi": 72, "xhdpi": 96, "xxhdpi": 144, "xxxhdpi": 192}
for density, px in sizes.items():
    d = res_dir / f"mipmap-{density}"
    d.mkdir(parents=True, exist_ok=True)
    im.resize((px, px), Image.Resampling.LANCZOS).save(d / "ic_launcher.png")
    im.resize((px, px), Image.Resampling.LANCZOS).save(d / "ic_launcher_round.png")
    im_mask.resize((px, px), Image.Resampling.LANCZOS).save(d / "ic_launcher_foreground.png")
print("Updated mipmap launcher icons")
`,
      path.join(MAIN_DIR, "res"),
      srcIcon512,
      srcIconMask,
    ]);
  } catch (err) {
    console.warn("[WARN] Could not resize mipmap icons with python3 Pillow:", err.message);
  }
}

// 4. Verify bundled assets in android/app/src/main/assets/public/
const publicAssets = path.join(MAIN_DIR, "assets", "public");
for (const rel of [
  "index.html",
  "js/app.js",
  "model/model_card.json",
  "vendor/ort/ort-wasm-simd-threaded.wasm",
  "vendor/opencv/opencv.js",
]) {
  if (!fs.existsSync(path.join(publicAssets, rel))) {
    throw new Error(`Missing bundled asset in Capacitor Android assets/public: ${rel}`);
  }
}
console.log("[OK] Verified ORT WASM, OpenCV.js, and ONNX assets in Android assets/public/");
