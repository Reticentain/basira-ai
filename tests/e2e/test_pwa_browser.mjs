/**
 * tests/e2e/test_pwa_browser.mjs
 * ==============================
 * Playwright (Chromium) end-to-end browser test for the offline Basira AI PWA:
 *   1. Serves `app/` under a `/basira-ai/` subpath on 127.0.0.1
 *   2. Loads the page in Chromium and waits until the ONNX session is ready
 *      (`#captureLabel` enabled, no 404s or console errors)
 *   3. Uploads a synthetic fundus-like PNG and asserts `#resultSection` + disclaimer
 *   4. Waits for Service Worker caching, switches context offline (`setOffline(true)`),
 *      reloads, and asserts the app + inference still work offline.
 *
 * Usage:
 *   npm install --no-save playwright
 *   npx playwright install chromium
 *   node tests/e2e/test_pwa_browser.mjs
 */

import assert from "node:assert/strict";
import fs from "node:fs";
import http from "node:http";
import os from "node:os";
import path from "node:path";
import zlib from "node:zlib";
import { fileURLToPath } from "node:url";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const REPO_ROOT = path.resolve(__dirname, "..", "..");
const APP_DIR = path.join(REPO_ROOT, "app");

const MIME_TYPES = {
  ".html": "text/html; charset=utf-8",
  ".js": "application/javascript; charset=utf-8",
  ".mjs": "application/javascript; charset=utf-8",
  ".css": "text/css; charset=utf-8",
  ".json": "application/json; charset=utf-8",
  ".webmanifest": "application/manifest+json; charset=utf-8",
  ".wasm": "application/wasm",
  ".onnx": "application/octet-stream",
  ".png": "image/png",
  ".woff2": "font/woff2",
};

function crc32(buf) {
  let c = 0xffffffff;
  for (let i = 0; i < buf.length; i++) {
    c ^= buf[i];
    for (let k = 0; k < 8; k++) {
      c = (c >>> 1) ^ (c & 1 ? 0xedb88320 : 0);
    }
  }
  return (c ^ 0xffffffff) >>> 0;
}

function makeChunk(type, data) {
  const len = Buffer.alloc(4);
  len.writeUInt32BE(data.length, 0);
  const typeBuf = Buffer.from(type, "ascii");
  const crcBuf = Buffer.alloc(4);
  crcBuf.writeUInt32BE(crc32(Buffer.concat([typeBuf, data])), 0);
  return Buffer.concat([len, typeBuf, data, crcBuf]);
}

function createSyntheticFundusPng(width = 320, height = 240) {
  const raw = Buffer.alloc(height * (1 + width * 3));
  const cy = height / 2;
  const cx = width / 2;
  const r = Math.min(width, height) * 0.42;

  for (let y = 0; y < height; y++) {
    const rowStart = y * (1 + width * 3);
    raw[rowStart] = 0; // filter type 0
    for (let x = 0; x < width; x++) {
      const px = rowStart + 1 + x * 3;
      const d = Math.hypot(x - cx, y - cy);
      if (d <= r) {
        const wave = Math.round(14 * Math.sin(x * 0.25) * Math.cos(y * 0.25));
        raw[px] = Math.min(255, Math.max(0, 175 + wave));
        raw[px + 1] = Math.min(255, Math.max(0, 95 + wave));
        raw[px + 2] = Math.min(255, Math.max(0, 50 + Math.floor(wave / 2)));
      }
    }
  }

  const ihdr = Buffer.alloc(13);
  ihdr.writeUInt32BE(width, 0);
  ihdr.writeUInt32BE(height, 4);
  ihdr[8] = 8; // bit depth
  ihdr[9] = 2; // RGB
  const idat = zlib.deflateSync(raw);
  return Buffer.concat([
    Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]),
    makeChunk("IHDR", ihdr),
    makeChunk("IDAT", idat),
    makeChunk("IEND", Buffer.alloc(0)),
  ]);
}

function createNonEyePng(width = 320, height = 240) {
  const raw = Buffer.alloc(height * (1 + width * 3));
  for (let y = 0; y < height; y++) {
    const rowStart = y * (1 + width * 3);
    raw[rowStart] = 0;
    for (let x = 0; x < width; x++) {
      const px = rowStart + 1 + x * 3;
      raw[px] = 40;
      raw[px + 1] = Math.round(120 + (100 * y) / height);
      raw[px + 2] = 220;
    }
  }
  const ihdr = Buffer.alloc(13);
  ihdr.writeUInt32BE(width, 0);
  ihdr.writeUInt32BE(height, 4);
  ihdr[8] = 8;
  ihdr[9] = 2;
  const idat = zlib.deflateSync(raw);
  return Buffer.concat([
    Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]),
    makeChunk("IHDR", ihdr),
    makeChunk("IDAT", idat),
    makeChunk("IEND", Buffer.alloc(0)),
  ]);
}

function startSubpathServer(subpath = "/basira-ai") {
  const server = http.createServer((req, res) => {
    const urlPath = decodeURIComponent((req.url || "/").split("?")[0]);
    if (!urlPath.startsWith(subpath)) {
      res.writeHead(404);
      res.end("Not Found (outside subpath)");
      return;
    }
    let rel = urlPath.slice(subpath.length);
    if (rel === "" || rel === "/") rel = "/index.html";
    const filePath = path.normalize(path.join(APP_DIR, rel));
    if (!filePath.startsWith(APP_DIR) || !fs.existsSync(filePath) || fs.statSync(filePath).isDirectory()) {
      res.writeHead(404);
      res.end("Not Found");
      return;
    }
    const ext = path.extname(filePath).toLowerCase();
    res.writeHead(200, { "Content-Type": MIME_TYPES[ext] || "application/octet-stream" });
    fs.createReadStream(filePath).pipe(res);
  });

  return new Promise((resolve) => {
    server.listen(0, "127.0.0.1", () => {
      const addr = server.address();
      resolve({ server, port: addr.port, baseUrl: `http://127.0.0.1:${addr.port}${subpath}/` });
    });
  });
}

async function main() {
  let playwright;
  try {
    playwright = await import("playwright");
  } catch {
    console.error("Playwright is not installed. Run: npm install --no-save playwright && npx playwright install chromium");
    process.exit(1);
  }

  const { server, baseUrl } = await startSubpathServer("/basira-ai");
  const tmpPng = path.join(os.tmpdir(), `basira_e2e_fundus_${process.pid}.png`);
  const tmpNonEyePng = path.join(os.tmpdir(), `basira_e2e_noneye_${process.pid}.png`);
  fs.writeFileSync(tmpPng, createSyntheticFundusPng(320, 240));
  fs.writeFileSync(tmpNonEyePng, createNonEyePng(320, 240));

  const browser = await playwright.chromium.launch({ headless: true });
  try {
    const context = await browser.newContext();
    const page = await context.newPage();

    const consoleErrors = [];
    const pageErrors = [];
    const badResponses = [];
    page.on("console", (msg) => {
      if (msg.type() === "error") consoleErrors.push(msg.text());
    });
    page.on("pageerror", (err) => pageErrors.push(String(err)));
    page.on("response", (resp) => {
      if (resp.status() >= 400) badResponses.push(`${resp.status()} ${resp.url()}`);
    });

    // 1. Online load under /basira-ai/ subpath
    await page.goto(baseUrl, { waitUntil: "domcontentloaded" });
    await page.waitForFunction(
      () => {
        const lbl = document.getElementById("captureLabel");
        return lbl && !lbl.classList.contains("disabled");
      },
      { timeout: 60000 }
    );
    const onlineStatus = await page.textContent("#runtimeStatus");
    assert.ok(onlineStatus && onlineStatus.includes("Ready"), `Unexpected status: ${onlineStatus}`);

    // Wait for Service Worker precache to finish
    await page.evaluate(async () => {
      if ("serviceWorker" in navigator) {
        await navigator.serviceWorker.ready;
      }
    });

    // Upload synthetic fundus PNG
    await page.setInputFiles("#fileInput", tmpPng);
    await page.waitForFunction(
      () => !document.getElementById("resultSection").classList.contains("hidden"),
      { timeout: 60000 }
    );
    const discOnline = await page.textContent("#disclaimerText");
    assert.ok(discOnline && discOnline.toLowerCase().includes("not a medical device"));
    assert.equal(consoleErrors.length, 0, `Console errors online: ${consoleErrors.join("; ")}`);
    assert.equal(pageErrors.length, 0, `Page errors online: ${pageErrors.join("; ")}`);
    assert.equal(badResponses.length, 0, `HTTP >=400 responses online: ${badResponses.join("; ")}`);
    console.log("[PASS] Online /basira-ai/ PWA session ready, inference & disclaimer verified.");

    // 1b. Upload a non-eye image and verify "Not a retinal image" with no referral result
    await page.setInputFiles("#fileInput", tmpNonEyePng);
    await page.waitForFunction(
      () => !document.getElementById("retakeBox").classList.contains("hidden"),
      { timeout: 60000 }
    );
    const retakeTitle = await page.textContent("#retakeTitle");
    const screeningHidden = await page.evaluate(() =>
      document.getElementById("screeningBox").classList.contains("hidden")
    );
    assert.equal(retakeTitle, "Not a retinal image");
    assert.equal(screeningHidden, true, "Referral screeningBox must stay hidden for non-eye image");
    console.log("[PASS] Non-eye image rejected with 'Not a retinal image' and no referral result.");

    // 2. Offline reload with network blocked
    await context.setOffline(true);
    await page.reload({ waitUntil: "domcontentloaded" });
    await page.waitForFunction(
      () => {
        const lbl = document.getElementById("captureLabel");
        return lbl && !lbl.classList.contains("disabled");
      },
      { timeout: 60000 }
    );
    await page.setInputFiles("#fileInput", tmpPng);
    await page.waitForFunction(
      () => !document.getElementById("resultSection").classList.contains("hidden"),
      { timeout: 60000 }
    );
    const discOffline = await page.textContent("#disclaimerText");
    assert.ok(discOffline && discOffline.toLowerCase().includes("not a medical device"));
    assert.equal(consoleErrors.length, 0, `Console errors offline: ${consoleErrors.join("; ")}`);
    assert.equal(pageErrors.length, 0, `Page errors offline: ${pageErrors.join("; ")}`);
    console.log("[PASS] Offline reload & inference verified with network blocked.");
  } finally {
    await browser.close();
    server.close();
    if (fs.existsSync(tmpPng)) fs.unlinkSync(tmpPng);
    if (fs.existsSync(tmpNonEyePng)) fs.unlinkSync(tmpNonEyePng);
  }
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
