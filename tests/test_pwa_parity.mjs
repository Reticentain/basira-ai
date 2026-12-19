/**
 * tests/test_pwa_parity.mjs
 * ==========================
 * Node.js parity & AUC verification for the Phase 8 offline PWA (app/).
 *
 * Modes:
 *   1. Self-contained mode (default, runs everywhere with Node >= 18):
 *      node tests/test_pwa_parity.mjs
 *      - Verifies OpenCV.js Stage-1 preprocessing shapes, border cropping, CLAHE,
 *        zeroed background masks, ImageNet normalization, Quality Gate 5% tier
 *        rejection/acceptance, EN/UR i18n strings, and offline PWA asset integrity.
 *
 *   2. Full Python-vs-JS Parity & 200-image Val AUC mode (in Colab / with data):
 *      node tests/test_pwa_parity.mjs \
 *        --cache-dir /content/cache/v2_s256_crop1_clahe1_clip2.0_grid8x8 \
 *        --val-csv /content/drive/MyDrive/basira/reports/b0_referable_augrobust_s42/eyepacs_val_predictions.csv \
 *        --onnx app/model/model.onnx \
 *        --model-card app/model/model_card.json
 */

import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { createRequire } from "node:module";
import { fileURLToPath } from "node:url";

const require = createRequire(import.meta.url);
const __dirname = path.dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = path.resolve(__dirname, "..");
const APP_DIR = path.join(REPO_ROOT, "app");

const cvRaw = require(path.join(APP_DIR, "vendor", "opencv", "opencv.js"));
const BasiraPreprocess = require(path.join(APP_DIR, "js", "preprocess.js"));
const BasiraQualityGate = require(path.join(APP_DIR, "js", "quality_gate.js"));
const BasiraI18n = require(path.join(APP_DIR, "js", "i18n.js"));

function parseCliArgs(argv) {
  const args = {};
  for (let i = 0; i < argv.length; i++) {
    if (argv[i].startsWith("--") && i + 1 < argv.length) {
      args[argv[i].slice(2)] = argv[i + 1];
      i++;
    }
  }
  return args;
}

function makeSyntheticFundus(h = 300, w = 420, radius = 120, noisy = false) {
  const buf = new Uint8Array(h * w * 3);
  const cy = Math.floor(h / 2);
  const cx = Math.floor(w / 2);
  let state = 42;
  const rand = () => {
    state = (state * 1664525 + 1013904223) >>> 0;
    return state / 4294967296;
  };
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const dx = x - cx;
      const dy = y - cy;
      if (dx * dx + dy * dy <= radius * radius) {
        const idx = (y * w + x) * 3;
        const stripe = ((x + y) % 16) < 4 ? -30 : 10;
        let r = 175 + stripe;
        let g = 90 + Math.floor(stripe / 2);
        let b = 35;
        if (noisy) {
          const n = Math.round((rand() - 0.5) * 140);
          r += n;
          g += n;
          b += n;
        }
        buf[idx] = Math.max(1, Math.min(255, r));
        buf[idx + 1] = Math.max(1, Math.min(255, g));
        buf[idx + 2] = Math.max(1, Math.min(255, b));
      }
    }
  }
  return buf;
}

function computeRocAuc(yTrue, yScore) {
  const pairs = yTrue.map((y, i) => ({ y, s: yScore[i] })).sort((a, b) => b.s - a.s);
  const nPos = yTrue.filter((y) => y === 1).length;
  const nNeg = yTrue.length - nPos;
  if (nPos === 0 || nNeg === 0) return NaN;

  let tp = 0;
  let fp = 0;
  let prevTp = 0;
  let prevFp = 0;
  let auc = 0;
  let prevScore = Infinity;

  for (const p of pairs) {
    if (p.s !== prevScore) {
      auc += (fp - prevFp) * (tp + prevTp) * 0.5;
      prevScore = p.s;
      prevTp = tp;
      prevFp = fp;
    }
    if (p.y === 1) tp++;
    else fp++;
  }
  auc += (fp - prevFp) * (tp + prevTp) * 0.5;
  return auc / (nPos * nNeg);
}

function runOfflineAssetsAndUITests(cv) {
  // 1. Verify required vendored & offline PWA assets exist
  const requiredFiles = [
    "index.html",
    "styles.css",
    "manifest.webmanifest",
    "sw.js",
    "js/app.js",
    "js/i18n.js",
    "js/preprocess.js",
    "js/quality_gate.js",
    "vendor/ort/ort.wasm.min.js",
    "vendor/ort/ort-wasm-simd-threaded.mjs",
    "vendor/ort/ort-wasm-simd-threaded.wasm",
    "vendor/opencv/opencv.js",
    "vendor/fonts/noto-nastaliq-urdu-arabic-400-normal.woff2",
    "vendor/fonts/noto-nastaliq-urdu-arabic-700-normal.woff2",
    "icons/icon-192.png",
    "icons/icon-512.png",
    "model/model_card.json",
  ];
  for (const rel of requiredFiles) {
    const full = path.join(APP_DIR, rel);
    assert.ok(fs.existsSync(full), `Missing offline PWA asset: app/${rel}`);
  }

  // Ensure no CDN URLs in HTML/CSS/JS (allow only the optional APK release download URL)
  const allowedExternal = new Set([
    "https://github.com/centralmycee-code/basira-ai/releases/download/apk-latest/basira-ai.apk",
  ]);
  for (const f of ["index.html", "styles.css", "sw.js", "js/app.js"]) {
    const txt = fs.readFileSync(path.join(APP_DIR, f), "utf8");
    const matches = txt.match(/https?:\/\/[^\s"'`<>]+/gi) || [];
    const disallowed = matches.filter((u) => !allowedExternal.has(u));
    assert.equal(disallowed.length, 0, `External CDN/HTTP URL found in app/${f}: ${disallowed.join(", ")}`);
  }

  // Verify input capture, i18n EN/UR RTL, and mandatory disclaimer
  const html = fs.readFileSync(path.join(APP_DIR, "index.html"), "utf8");
  assert.ok(html.includes('id="cameraInput"') && html.includes('capture="environment"'), "Missing camera input with capture=environment");
  assert.ok(
    /<input\b[^>]*id="fileInput"[^>]*accept="image\/\*"[^>]*>/i.test(html) &&
      !/<input\b[^>]*id="fileInput"[^>]*capture/i.test(html),
    "Gallery fileInput must accept image/* without capture attribute"
  );
  assert.equal(BasiraI18n.STRINGS.en.captureButton, "Take photo");
  assert.equal(BasiraI18n.STRINGS.en.galleryButton, "Choose from gallery");
  assert.ok(BasiraI18n.STRINGS.ur.captureButton.length > 0);
  assert.ok(BasiraI18n.STRINGS.ur.galleryButton.length > 0);
  assert.equal(BasiraI18n.STRINGS.en.dir, "ltr");
  assert.equal(BasiraI18n.STRINGS.ur.dir, "rtl");
  assert.ok(BasiraI18n.STRINGS.en.disclaimerText.toLowerCase().includes("not a medical device"));
  assert.ok(BasiraI18n.STRINGS.ur.retakeTitle.length > 0);
  assert.equal(BasiraI18n.STRINGS.en.notRetinalTitle, "Not a retinal image");
  assert.ok(BasiraI18n.STRINGS.ur.notRetinalTitle.length > 0);
  assert.ok(BasiraI18n.STRINGS.en.retinalWarnBody.includes("doesn't look like a retinal fundus photograph"));
  assert.ok(BasiraI18n.STRINGS.ur.retinalWarnBody.length > 0);
  assert.equal(BasiraI18n.STRINGS.en.showAnywayBtn, "Show result anyway");
  assert.ok(BasiraI18n.STRINGS.ur.showAnywayBtn.length > 0);
  assert.equal(BasiraI18n.STRINGS.en.unverifiedBadge, "Unverified input");
  assert.ok(BasiraI18n.STRINGS.ur.unverifiedBadge.length > 0);
  assert.ok(BasiraI18n.STRINGS.en.uploadFundusNote.includes("Use only retinal fundus photographs"));
  assert.ok(BasiraI18n.STRINGS.ur.uploadFundusNote.length > 0);
  assert.ok(html.includes('id="uploadFundusNote"'), "Missing upload fundus note element");
  assert.ok(html.includes('id="retinalWarnBox"'), "Missing retinalWarnBox element");
  assert.ok(html.includes('id="showAnywayBtn"'), "Missing showAnywayBtn element");
  assert.ok(html.includes('id="unverifiedBadge"'), "Missing unverifiedBadge element");
  assert.ok(html.includes('id="latencyDetails"'), "Missing collapsible latency details element");

  const card = JSON.parse(fs.readFileSync(path.join(APP_DIR, "model/model_card.json"), "utf8"));
  assert.ok(["block", "warn", "off"].includes(card.retinal_check_mode), `Invalid retinal_check_mode: ${card.retinal_check_mode}`);
  assert.equal(card.retinal_check_mode, "warn");

  // 2. Test JS Stage-1 preprocessing + normalization + Quality Gate on 20 synthetic images
  const size = 256;
  const mean = [0.485, 0.456, 0.406];
  const std = [0.229, 0.224, 0.225];
  const expectedBg = mean.map((m, c) => -m / std[c]);

  const cleanMetrics = [];
  for (let i = 0; i < 20; i++) {
    const raw = makeSyntheticFundus(300 + (i % 3) * 20, 400 + (i % 4) * 15, 110 + (i % 5) * 4, false);
    const outRgb = BasiraPreprocess.cropAndEnhance(cv, raw, 400 + (i % 4) * 15, 300 + (i % 3) * 20, 3, {
      size,
      applyClahe: true,
      claheClipLimit: 2.0,
      claheTileGrid: [8, 8],
      tol: 10,
    });
    assert.equal(outRgb.length, size * size * 3);
    // Corner pixel (0, 0) must remain strictly zeroed [0, 0, 0]
    assert.equal(outRgb[0], 0);
    assert.equal(outRgb[1], 0);
    assert.equal(outRgb[2], 0);

    const tensor = BasiraPreprocess.toTensorAndNormalize(outRgb, size, mean, std);
    assert.equal(tensor.length, 3 * size * size);
    assert.ok(Math.abs(tensor[0] - expectedBg[0]) < 1e-5);
    assert.ok(Math.abs(tensor[size * size] - expectedBg[1]) < 1e-5);
    assert.ok(Math.abs(tensor[2 * size * size] - expectedBg[2]) < 1e-5);

    const qm = BasiraQualityGate.computeImageQualityMetrics(cv, outRgb, size, true);
    assert.ok(qm.sharpness > 0 && qm.mean_brightness > 0 && qm.retina_fill_fraction > 0);
    cleanMetrics.push(qm);
  }

  // Quality Gate 5% tier rejection check on noisy synthetic image
  const noisyRaw = makeSyntheticFundus(300, 400, 120, true);
  const noisyRgb = BasiraPreprocess.cropAndEnhance(cv, noisyRaw, 400, 300, 3, { size, applyClahe: true });
  const noisyQm = BasiraQualityGate.computeImageQualityMetrics(cv, noisyRgb, size, true);
  assert.ok(noisyQm.noise_sigma > cleanMetrics[0].noise_sigma * 2.0, "noise_sigma must jump on noisy image");

  const mockGateCfg = {
    composite_score_threshold: -5.0,
    noise_sigma_threshold: cleanMetrics[0].noise_sigma * 1.5,
    stats: {
      sharp_mean: Math.log1p(cleanMetrics[0].sharpness),
      sharp_std: 1.0,
      contrast_mean: cleanMetrics[0].contrast,
      contrast_std: 5.0,
      fill_mean: cleanMetrics[0].retina_fill_fraction,
      fill_std: 0.05,
      bright_median: cleanMetrics[0].mean_brightness,
      bright_std: 10.0,
    },
  };
  assert.equal(BasiraQualityGate.evaluateQualityGate(cleanMetrics[0], mockGateCfg).rejected, false);
  assert.equal(BasiraQualityGate.evaluateQualityGate(noisyQm, mockGateCfg).rejected, true);

  // Separate RetinalImageCheck parity check
  const mockRetinalCfg = {
    is_fitted: true,
    message: "Not a retinal image",
    bounds: {
      fill_min: 0.35,
      fill_max: 0.90,
      rg_min: 1.05,
      rg_max: 3.0,
      rb_min: 1.10,
      rb_max: 5.0,
      min_brightness: 15.0,
      min_corner_black: 0.50,
    },
  };
  const retinalOk = BasiraQualityGate.evaluateRetinalCheck(cleanMetrics[0], mockRetinalCfg);
  assert.equal(retinalOk.rejected, false, "Synthetic fundus should pass RetinalImageCheck");

  // Flat grey & flat black non-retinal images must be rejected with "Not a retinal image"
  const flatGrey = new Uint8Array(size * size * 3).fill(128);
  const flatGreyQm = BasiraQualityGate.computeImageQualityMetrics(cv, flatGrey, size, true);
  const flatGreyRes = BasiraQualityGate.evaluateRetinalCheck(flatGreyQm, mockRetinalCfg);
  assert.equal(flatGreyRes.rejected, true);
  assert.equal(flatGreyRes.message, "Not a retinal image");

  const flatBlack = new Uint8Array(size * size * 3).fill(0);
  const flatBlackQm = BasiraQualityGate.computeImageQualityMetrics(cv, flatBlack, size, true);
  const flatBlackRes = BasiraQualityGate.evaluateRetinalCheck(flatBlackQm, mockRetinalCfg);
  assert.equal(flatBlackRes.rejected, true);
  assert.equal(flatBlackRes.message, "Not a retinal image");

  // Stage-2 FeatureOOD parity check in JS
  const mockOodCfg = {
    is_fitted: true,
    reg_eps: 1e-4,
    threshold: 5.0,
    mean: [0.0, 0.0, 0.0, 0.0],
    pca_components: [
      [1.0, 0.0, 0.0, 0.0],
      [0.0, 1.0, 0.0, 0.0],
    ],
    eigenvalues: [1.0, 1.0],
    message: "Not a retinal image",
  };
  const inFeat = new Float32Array([0.1, 0.1, 0.1, 0.1, 0.2, 0.2, 0.2, 0.2, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
  const oodFeat = new Float32Array([10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
  assert.equal(BasiraQualityGate.evaluateFeatureOOD(inFeat, [1, 4, 2, 2], mockOodCfg).rejected, false);
  const oodRes = BasiraQualityGate.evaluateFeatureOOD(oodFeat, [1, 4, 2, 2], mockOodCfg);
  assert.equal(oodRes.rejected, true);
  assert.equal(oodRes.message, "Not a retinal image");

  // Supervised FeatureProbe parity check in JS (dot product + bias + sigmoid)
  const mockProbeCfg = {
    is_fitted: true,
    bias: -0.5,
    threshold: 0.5,
    weights: [1.0, 1.0, 0.0, 0.0],
    message: "Not a retinal image",
  };
  const posFeat = new Float32Array([2.0, 2.0, 2.0, 2.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
  const negFeat = new Float32Array([-2.0, -2.0, -2.0, -2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
  const posProbeRes = BasiraQualityGate.evaluateFeatureProbe(posFeat, [1, 4, 2, 2], mockProbeCfg);
  const negProbeRes = BasiraQualityGate.evaluateFeatureProbe(negFeat, [1, 4, 2, 2], mockProbeCfg);
  assert.equal(posProbeRes.rejected, false);
  assert.equal(negProbeRes.rejected, true);
  assert.equal(negProbeRes.message, "Not a retinal image");
  assert.ok(Math.abs(posProbeRes.prob - 1.0 / (1.0 + Math.exp(-2.5))) < 1e-6);

  console.log("[PASS] Offline PWA assets, EN/UR RTL i18n, Stage-1 OpenCV.js preprocessing, 5% Quality Gate, and RetinalImageCheck (S1+S2+Probe) checks passed (20 synthetic images).");
}

async function runRealDataParityAndAuc(cv, args) {
  let ort;
  let usingWasmFallback = false;
  try {
    ort = require("onnxruntime-node");
  } catch {
    ort = require(path.join(APP_DIR, "vendor", "ort", "ort.wasm.min.js"));
    usingWasmFallback = true;
  }
  if (usingWasmFallback && ort?.env?.wasm) {
    ort.env.wasm.wasmPaths = path.join(APP_DIR, "vendor", "ort") + path.sep;
    ort.env.wasm.numThreads = 1;
  }
  const { execFileSync } = await import("node:child_process");

  const card = JSON.parse(fs.readFileSync(args["model-card"] || path.join(APP_DIR, "model", "model_card.json"), "utf8"));
  const size = card.input.size || 256;
  const mean = card.input.mean;
  const std = card.input.std;

  const csvLines = fs.readFileSync(args["val-csv"], "utf8").trim().split(/\r?\n/);
  const headers = csvLines[0].split(",");
  const idIdx = headers.indexOf("image_id");
  const gradeIdx = headers.indexOf("grade");

  const rows = csvLines.slice(1, 201).map((line) => {
    const cols = line.split(",");
    return { image_id: cols[idIdx], grade: parseInt(cols[gradeIdx], 10) };
  });

  // Load cached Python PNGs via helper Python snippet to raw RGB bytes for exact tensor parity on 20 images
  const cacheDir = args["cache-dir"];
  const pyOut = execFileSync(
    "python",
    [
      "-c",
      `
import json, pathlib, sys, numpy as np
from PIL import Image
cdir = pathlib.Path(sys.argv[1])
ids = json.loads(sys.argv[2])
out = []
for iid in ids:
    p = cdir / "eyepacs_train" / (pathlib.Path(iid).stem + ".png")
    arr = np.array(Image.open(p).convert("RGB"), dtype=np.uint8)
    out.append(arr.tobytes().hex())
print(json.dumps(out))
`,
      cacheDir,
      JSON.stringify(rows.slice(0, 20).map((r) => r.image_id)),
    ],
    { maxBuffer: 64 * 1024 * 1024 }
  );
  const hexImages = JSON.parse(pyOut.toString("utf8"));

  let totalAbsDiff = 0;
  let totalElems = 0;
  for (let i = 0; i < hexImages.length; i++) {
    const pyBytes = Uint8Array.from(Buffer.from(hexImages[i], "hex"));
    const pyTensor = BasiraPreprocess.toTensorAndNormalize(pyBytes, size, mean, std);
    const jsRgb = BasiraPreprocess.cropAndEnhance(cv, pyBytes, size, size, 3, {
      size,
      applyClahe: false, // cached PNG already has Stage-1 applied; re-running cropBlackBorders erodes outer edge
    });
    const jsTensor = BasiraPreprocess.toTensorAndNormalize(jsRgb, size, mean, std);
    for (let k = 0; k < jsTensor.length; k++) {
      totalAbsDiff += Math.abs(jsTensor[k] - pyTensor[k]);
    }
    totalElems += jsTensor.length;
  }
  const meanAbsDiff = totalAbsDiff / totalElems;
  console.log(`[PARITY] Mean abs tensor difference (20 cached images, re-cropped): ${meanAbsDiff.toFixed(6)}`);

  // 200-image val AUC + paired Python vs JS logits through ONNX model
  const recFile = card.model?.recommended_file;
  const recPath = recFile ? path.join(APP_DIR, "model", recFile) : null;
  const modelPath = path.resolve(
    args.onnx || (recPath && fs.existsSync(recPath) ? recPath : path.join(APP_DIR, "model", "model.onnx"))
  );
  const modelBytes = new Uint8Array(fs.readFileSync(modelPath));
  const sess = await ort.InferenceSession.create(modelBytes);
  const inputName = sess.inputNames[0];
  const outputName = sess.outputNames[0];

  const pyBatch = JSON.parse(
    execFileSync(
      "python",
      [
        "-c",
        `
import json, pathlib, sys, numpy as np, onnxruntime as ort
from PIL import Image
cdir = pathlib.Path(sys.argv[1])
ids = json.loads(sys.argv[2])
onnx_path = sys.argv[3]
mean = np.array(json.loads(sys.argv[4]), dtype=np.float32).reshape(1, 3, 1, 1)
std = np.array(json.loads(sys.argv[5]), dtype=np.float32).reshape(1, 3, 1, 1)

sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
in_name = sess.get_inputs()[0].name
out_name = sess.get_outputs()[0].name

hex_list = []
py_logits = []
for i in ids:
    arr = np.array(Image.open(cdir / "eyepacs_train" / (pathlib.Path(i).stem + ".png")).convert("RGB"), dtype=np.uint8)
    hex_list.append(arr.tobytes().hex())
    x = (arr.astype(np.float32) / 255.0).transpose(2, 0, 1)[None, ...]
    x = (x - mean) / std
    logit = float(np.asarray(sess.run([out_name], {in_name: x})[0]).reshape(-1)[0])
    py_logits.append(logit)
print(json.dumps({"hex": hex_list, "py_logits": py_logits}))
`,
        cacheDir,
        JSON.stringify(rows.map((r) => r.image_id)),
        modelPath,
        JSON.stringify(mean),
        JSON.stringify(std),
      ],
      { maxBuffer: 256 * 1024 * 1024 }
    ).toString("utf8")
  );

  const allHex = pyBatch.hex;
  const pyLogits = pyBatch.py_logits;
  const opThreshold = Number(card.calibration.operating_threshold);
  const slope = Number(card.calibration.slope);
  const intercept = Number(card.calibration.intercept);

  const yTrue = [];
  const pyProb = [];
  const jsProb = [];
  let sumAbsLogitDiff = 0;
  let maxAbsLogitDiff = 0;
  let disagreements = 0;

  for (let i = 0; i < rows.length; i++) {
    const rgb = Uint8Array.from(Buffer.from(allHex[i], "hex"));
    const tensorData = BasiraPreprocess.toTensorAndNormalize(rgb, size, mean, std);
    const out = await sess.run({ [inputName]: new ort.Tensor("float32", tensorData, [1, 3, size, size]) });
    const jsLogit = Number(out[outputName].data[0]);
    const pyLogit = Number(pyLogits[i]);

    const diff = Math.abs(jsLogit - pyLogit);
    sumAbsLogitDiff += diff;
    if (diff > maxAbsLogitDiff) maxAbsLogitDiff = diff;

    const pPy = 1.0 / (1.0 + Math.exp(-(slope * pyLogit + intercept)));
    const pJs = 1.0 / (1.0 + Math.exp(-(slope * jsLogit + intercept)));
    if ((pPy >= opThreshold) !== (pJs >= opThreshold)) {
      disagreements++;
    }

    yTrue.push(rows[i].grade >= 2 ? 1 : 0);
    pyProb.push(pPy);
    jsProb.push(pJs);
  }

  const pyAuc = computeRocAuc(yTrue, pyProb);
  const jsAuc = computeRocAuc(yTrue, jsProb);
  const meanAbsLogitDiff = sumAbsLogitDiff / rows.length;

  console.log(`[AUC] Python AUC (200 eyepacs_val): ${pyAuc.toFixed(4)}`);
  console.log(`[AUC] JS AUC     (200 eyepacs_val): ${jsAuc.toFixed(4)}`);
  console.log(`[PARITY] Mean |logit diff|: ${meanAbsLogitDiff.toFixed(6)} | Max |logit diff|: ${maxAbsLogitDiff.toFixed(6)}`);
  console.log(`[PARITY] Refer/no-refer disagreements @ threshold ${opThreshold.toFixed(4)}: ${disagreements} / ${rows.length}`);
  assert.ok(jsAuc > 0.75, `Expected JS val AUC > 0.75, got ${jsAuc}`);
}

const cv = await BasiraPreprocess.resolveOpenCV(cvRaw);
runOfflineAssetsAndUITests(cv);

const cliArgs = parseCliArgs(process.argv.slice(2));
if (cliArgs["cache-dir"] && cliArgs["val-csv"]) {
  await runRealDataParityAndAuc(cv, cliArgs);
} else {
  console.log("[INFO] Pass --cache-dir and --val-csv to also run 20-image Python parity & 200-image val AUC.");
}
