/**
 * scripts/js_retinal_runner.mjs
 * =============================
 * Headless Node runner for two-stage PWA Retinal Check parity:
 *   Stage 1: BasiraQualityGate.computeImageQualityMetrics + evaluateRetinalCheck
 *   Stage 2: BasiraQualityGate.evaluateFeatureOOD on ONNX last_features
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
    throw new Error("Usage: node scripts/js_retinal_runner.mjs <input.json>");
  }
  const payload = JSON.parse(fs.readFileSync(inputPath, "utf8"));
  const size = payload.size || 256;
  const retinalCfg = payload.retinal_check;
  const featureOodCfg = retinalCfg?.feature_ood;
  const items = payload.items || [];

  const cv = await loadOpenCV();
  const BasiraQualityGate = require(path.join(REPO_ROOT, "app", "js", "quality_gate.js"));

  const out = [];
  for (const item of items) {
    const rgb = Uint8Array.from(Buffer.from(item.rgb_hex, "hex"));
    const qm = BasiraQualityGate.computeImageQualityMetrics(cv, rgb, size, true);
    const s1 = BasiraQualityGate.evaluateRetinalCheck(qm, retinalCfg);

    let s2 = { available: false, rejected: false, distance: null };
    if (item.features_f32_hex && item.feature_shape && featureOodCfg?.is_fitted) {
      const buf = Buffer.from(item.features_f32_hex, "hex");
      const featF32 = new Float32Array(buf.buffer, buf.byteOffset, buf.byteLength / 4);
      s2 = BasiraQualityGate.evaluateFeatureOOD(featF32, item.feature_shape, featureOodCfg);
    }

    out.push({
      s1_rejected: Boolean(s1.rejected),
      s2_rejected: Boolean(s2.rejected),
      s2_distance: s2.distance,
      rejected: Boolean(s1.rejected || s2.rejected),
    });
  }

  process.stdout.write(JSON.stringify(out));
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
