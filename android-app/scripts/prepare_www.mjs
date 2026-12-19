/**
 * android-app/scripts/prepare_www.mjs
 * ===================================
 * Copies ../app/ into android-app/www/ for Capacitor bundling without
 * altering any PWA logic, and verifies critical offline assets exist.
 */

import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const ANDROID_APP_DIR = path.resolve(__dirname, "..");
const SRC_APP_DIR = path.resolve(ANDROID_APP_DIR, "..", "app");
const WWW_DIR = path.join(ANDROID_APP_DIR, "www");

if (!fs.existsSync(SRC_APP_DIR)) {
  throw new Error(`Source PWA directory not found: ${SRC_APP_DIR}`);
}

fs.rmSync(WWW_DIR, { recursive: true, force: true });
fs.cpSync(SRC_APP_DIR, WWW_DIR, { recursive: true });

const required = [
  "index.html",
  "js/app.js",
  "model/model_card.json",
  "vendor/opencv/opencv.js",
  "vendor/ort/ort.wasm.min.js",
  "vendor/ort/ort-wasm-simd-threaded.mjs",
  "vendor/ort/ort-wasm-simd-threaded.wasm",
];
for (const rel of required) {
  const p = path.join(WWW_DIR, rel);
  if (!fs.existsSync(p)) {
    throw new Error(`Missing required bundled asset in www/: ${rel}`);
  }
}

const modelFiles = fs
  .readdirSync(path.join(WWW_DIR, "model"))
  .filter((f) => f.endsWith(".onnx"));
if (modelFiles.length === 0) {
  throw new Error("No .onnx model file found in www/model/");
}

console.log(`[OK] Copied app/ -> android-app/www/ (models: ${modelFiles.join(", ")})`);
