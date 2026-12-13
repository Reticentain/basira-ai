/**
 * tests/latency_benchmark.mjs
 * ===========================
 * Measures end-to-end PWA JS pipeline latency across 20 images using performance.now():
 *   - Stage 1 preprocessing (border crop, pad, resize, CLAHE, background zeroing)
 *   - RetinalImageCheck + 5% Quality Gate
 *   - Stage 2 normalization + ONNX Runtime inference (when model.onnx is present)
 *
 * Prints median and p95 total time (plus stage breakdown).
 *
 * Usage:
 *   node tests/latency_benchmark.mjs
 *   node tests/latency_benchmark.mjs --onnx app/model/model.onnx --n 20
 */

import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { createRequire } from "node:module";
import { fileURLToPath } from "node:url";

const require = createRequire(import.meta.url);
const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const REPO_ROOT = path.resolve(__dirname, "..");
const APP_DIR = path.join(REPO_ROOT, "app");

function parseArgs(argv) {
  const out = { n: 20 };
  for (let i = 2; i < argv.length; i++) {
    const k = argv[i];
    if (k.startsWith("--") && i + 1 < argv.length) {
      out[k.slice(2)] = argv[++i];
    }
  }
  return out;
}

function loadOpenCV() {
  return new Promise((resolve) => {
    const cvPath = path.join(APP_DIR, "vendor", "opencv", "opencv.js");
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

function makeSyntheticFundus(h, w, radius) {
  const rgb = new Uint8Array(h * w * 3);
  const cy = Math.floor(h / 2);
  const cx = Math.floor(w / 2);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const idx = (y * w + x) * 3;
      const dist = Math.hypot(x - cx, y - cy);
      if (dist <= radius) {
        const wave = Math.round(12 * Math.sin(x * 0.25) * Math.cos(y * 0.25));
        rgb[idx] = Math.min(255, Math.max(0, 175 + wave));
        rgb[idx + 1] = Math.min(255, Math.max(0, 95 + wave));
        rgb[idx + 2] = Math.min(255, Math.max(0, 50 + Math.floor(wave / 2)));
      }
    }
  }
  return rgb;
}

function percentile(values, p) {
  const sorted = [...values].sort((a, b) => a - b);
  if (sorted.length === 0) return 0;
  const idx = (p / 100) * (sorted.length - 1);
  const lo = Math.floor(idx);
  const hi = Math.ceil(idx);
  if (lo === hi) return sorted[lo];
  const w = idx - lo;
  return sorted[lo] * (1 - w) + sorted[hi] * w;
}

async function main() {
  const args = parseArgs(process.argv);
  const nImages = Math.max(1, parseInt(args.n, 10) || 20);
  const cv = await loadOpenCV();

  const BasiraPreprocess = require(path.join(APP_DIR, "js", "preprocess.js"));
  const BasiraQualityGate = require(path.join(APP_DIR, "js", "quality_gate.js"));
  const card = JSON.parse(
    fs.readFileSync(args["model-card"] || path.join(APP_DIR, "model", "model_card.json"), "utf8")
  );

  const size = card.input?.size || 256;
  const mean = card.input?.mean || [0.485, 0.456, 0.406];
  const std = card.input?.std || [0.229, 0.224, 0.225];
  const prep = card.preprocessing || {};

  // Optional ONNX Runtime session if model.onnx is present
  const onnxPath = args.onnx
    ? path.resolve(args.onnx)
    : path.join(APP_DIR, "model", "model.onnx");
  let ort = null;
  let session = null;
  if (fs.existsSync(onnxPath)) {
    try {
      ort = require("onnxruntime-node");
      session = await ort.InferenceSession.create(onnxPath);
    } catch {
      session = null;
    }
  }

  const preprocessTimes = [];
  const gateTimes = [];
  const inferenceTimes = [];
  const totalTimes = [];

  for (let i = 0; i < nImages; i++) {
    const h = 300 + (i % 3) * 20;
    const w = 400 + (i % 4) * 15;
    const raw = makeSyntheticFundus(h, w, 110 + (i % 5) * 4);

    const tStart = performance.now();
    const outRgb = BasiraPreprocess.cropAndEnhance(cv, raw, w, h, 3, {
      size,
      applyClahe: prep.apply_clahe !== false,
      claheClipLimit: prep.clahe_clip_limit ?? 2.0,
      claheTileGrid: prep.clahe_tile_grid ?? [8, 8],
      tol: prep.border_crop_tol ?? 10,
    });
    const tPrepEnd = performance.now();

    const tGateStart = performance.now();
    const qm = BasiraQualityGate.computeImageQualityMetrics(cv, outRgb, size, true);
    BasiraQualityGate.evaluateRetinalCheck(qm, card.retinal_check);
    BasiraQualityGate.evaluateQualityGate(qm, card.quality_gate);
    const tGateEnd = performance.now();

    const tInfStart = performance.now();
    const tensorData = BasiraPreprocess.toTensorAndNormalize(outRgb, size, mean, std);
    if (session && ort) {
      const inputName = session.inputNames[0];
      const ortTensor = new ort.Tensor("float32", tensorData, [1, 3, size, size]);
      await session.run({ [inputName]: ortTensor });
    }
    const tInfEnd = performance.now();

    preprocessTimes.push(tPrepEnd - tStart);
    gateTimes.push(tGateEnd - tGateStart);
    inferenceTimes.push(tInfEnd - tInfStart);
    totalTimes.push(tInfEnd - tStart);
  }

  assert.equal(totalTimes.length, nImages);

  const summary = {
    n_images: nImages,
    with_onnx_inference: Boolean(session),
    median_total_ms: Number(percentile(totalTimes, 50).toFixed(2)),
    p95_total_ms: Number(percentile(totalTimes, 95).toFixed(2)),
    median_preprocess_ms: Number(percentile(preprocessTimes, 50).toFixed(2)),
    median_quality_gate_ms: Number(percentile(gateTimes, 50).toFixed(2)),
    median_inference_ms: Number(percentile(inferenceTimes, 50).toFixed(2)),
  };

  console.log("=== Basira PWA JS Latency Benchmark ===");
  console.log(`Images           : ${summary.n_images}`);
  console.log(`ONNX Inference   : ${summary.with_onnx_inference ? onnxPath : "skipped (normalize-only; no model.onnx found)"}`);
  console.log(`Median Total     : ${summary.median_total_ms.toFixed(2)} ms`);
  console.log(`p95 Total        : ${summary.p95_total_ms.toFixed(2)} ms`);
  console.log(
    `Stage Medians    : preprocess=${summary.median_preprocess_ms.toFixed(2)} ms | ` +
      `quality_gate=${summary.median_quality_gate_ms.toFixed(2)} ms | ` +
      `inference=${summary.median_inference_ms.toFixed(2)} ms`
  );
  console.log(JSON.stringify(summary));
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
