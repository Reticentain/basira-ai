/**
 * scripts/js_gate_runner.mjs
 * ==========================
 * Headless Node runner for app/js/quality_gate.js used by scripts/check_pwa_gate_parity.py.
 * Reads a JSON file containing { size, quality_gate, images_hex: [...] } and prints
 * JSON array of { composite_score, noise_sigma, rejected, reasons } per image.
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
    throw new Error("Usage: node scripts/js_gate_runner.mjs <input.json>");
  }
  const payload = JSON.parse(fs.readFileSync(inputPath, "utf8"));
  const size = payload.size || 256;
  const gateCfg = payload.quality_gate;
  const imagesHex = payload.images_hex || [];

  const cv = await loadOpenCV();
  const BasiraQualityGate = require(path.join(REPO_ROOT, "app", "js", "quality_gate.js"));

  const results = [];
  for (const hexStr of imagesHex) {
    const rgb = Uint8Array.from(Buffer.from(hexStr, "hex"));
    const metrics = BasiraQualityGate.computeImageQualityMetrics(cv, rgb, size, true);
    const gateRes = BasiraQualityGate.evaluateQualityGate(metrics, gateCfg);
    results.push({
      composite_score: gateRes.qualityScore,
      noise_sigma: metrics.noise_sigma,
      rejected: Boolean(gateRes.rejected),
      reasons: gateRes.reasons || [],
    });
  }

  process.stdout.write(JSON.stringify(results));
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
