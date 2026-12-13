/**
 * scripts/js_preprocess_runner.mjs
 * ==================================
 * Headless Node runner for app/js/preprocess.js used by scripts/check_pwa_preprocess_parity.py.
 * Runs each Stage-1 and Stage-2 step on raw RGB images and returns hex buffers per stage
 * so Python can measure stage-by-stage and end-to-end tensor parity.
 */

import fs from "node:fs";
import path from "node:path";
import { createRequire } from "node:module";
import { fileURLToPath } from "node:url";

const require = createRequire(import.meta.url);
const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const REPO_ROOT = path.resolve(__dirname, "..");

function loadOpenCV() {
  return new Promise((resolve) => {
    const cvPath = path.join(REPO_ROOT, "app", "vendor", "opencv", "opencv.js");
    const cv = require(cvPath);
    if (cv && typeof cv.Mat === "function") {
      resolve(cv);
      return;
    }
    if (cv && typeof cv.then === "function") {
      cv.then((inst) => resolve(inst));
      return;
    }
    cv.onRuntimeInitialized = () => resolve(cv);
  });
}

async function main() {
  const inputPath = process.argv[2];
  if (!inputPath) {
    throw new Error("Usage: node scripts/js_preprocess_runner.mjs <input.json>");
  }
  const payload = JSON.parse(fs.readFileSync(inputPath, "utf8"));
  const size = payload.size ?? 256;
  const applyClahe = payload.apply_clahe !== false;
  const clip = payload.clahe_clip_limit ?? 2.0;
  const grid = payload.clahe_tile_grid ?? [8, 8];
  const tol = payload.tol ?? 10;
  const mean = payload.mean ?? [0.485, 0.456, 0.406];
  const std = payload.std ?? [0.229, 0.224, 0.225];
  const images = payload.images || [];

  const cv = await loadOpenCV();
  const BasiraPreprocess = require(path.join(REPO_ROOT, "app", "js", "preprocess.js"));

  const out = [];
  for (const item of images) {
    const h = item.height;
    const w = item.width;
    const rawRgb = Uint8Array.from(Buffer.from(item.rgb_hex, "hex"));
    const srcMat = cv.matFromArray(h, w, cv.CV_8UC3, rawRgb);

    let cropped = null, mask = null, cropBox = null;
    let squared = null, squaredMask = null;
    const resized = new cv.Mat();
    const resizedMask = new cv.Mat();
    let enhanced = null;

    try {
      ({ cropped, mask, cropBox } = BasiraPreprocess.cropBlackBorders(cv, srcMat, tol));
      const croppedHex = Buffer.from(cropped.data).toString("hex");
      const croppedH = cropped.rows;
      const croppedW = cropped.cols;

      squared = BasiraPreprocess.padToSquare(cv, cropped, 0);
      squaredMask = BasiraPreprocess.padToSquare(cv, mask, 0);
      const paddedHex = Buffer.from(squared.data).toString("hex");
      const paddedSize = squared.rows;

      const interp = squared.rows >= size ? cv.INTER_AREA : cv.INTER_LINEAR;
      cv.resize(squared, resized, new cv.Size(size, size), 0, 0, interp);
      cv.resize(squaredMask, resizedMask, new cv.Size(size, size), 0, 0, cv.INTER_NEAREST);
      const resizedHex = Buffer.from(resized.data).toString("hex");

      if (applyClahe) {
        enhanced = BasiraPreprocess.applyClaheLab(cv, resized, clip, grid);
      } else {
        enhanced = resized.clone();
      }
      const claheHex = Buffer.from(enhanced.data).toString("hex");

      const stage1Bytes = new Uint8Array(enhanced.data);
      const maskData = resizedMask.data;
      for (let i = 0; i < size * size; i++) {
        if (maskData[i] === 0) {
          const b = i * 3;
          stage1Bytes[b] = 0;
          stage1Bytes[b + 1] = 0;
          stage1Bytes[b + 2] = 0;
        }
      }
      const stage1Hex = Buffer.from(stage1Bytes).toString("hex");
      const tensorF32 = BasiraPreprocess.toTensorAndNormalize(stage1Bytes, size, mean, std);
      const tensorHex = Buffer.from(tensorF32.buffer, tensorF32.byteOffset, tensorF32.byteLength).toString("hex");

      out.push({
        crop_box: cropBox,
        cropped_shape: [croppedH, croppedW],
        cropped_hex: croppedHex,
        padded_size: paddedSize,
        padded_hex: paddedHex,
        resized_hex: resizedHex,
        clahe_hex: claheHex,
        stage1_hex: stage1Hex,
        tensor_f32_hex: tensorHex,
      });
    } finally {
      srcMat.delete();
      if (cropped) cropped.delete();
      if (mask) mask.delete();
      if (squared) squared.delete();
      if (squaredMask) squaredMask.delete();
      resized.delete();
      resizedMask.delete();
      if (enhanced) enhanced.delete();
    }
  }

  process.stdout.write(JSON.stringify(out));
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
