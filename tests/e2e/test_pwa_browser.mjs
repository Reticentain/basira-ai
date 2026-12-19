/**
 * tests/e2e/test_pwa_browser.mjs
 * ==============================
 * Playwright (Chromium) end-to-end browser test at 390x844 for the offline Basira AI PWA:
 *   1. Serves `app/` under a `/basira-ai/` subpath on 127.0.0.1
 *   2. Captures 4 splash frames, verifies splash finishes & home screen becomes usable
 *   3. Uploads synthetic fundus, blurry/retake, and non-eye images in English & Urdu,
 *      asserting result states, disclaimer, and zero console/page/HTTP>=400 errors
 *   4. Saves screenshots to reports/ui_screenshots/
 *   5. Switches context offline (`setOffline(true)`), reloads, and verifies offline inference.
 *
 * Usage:
 *   npm install --no-save playwright
 *   npx playwright install chromium
 *   node tests/e2e/test_pwa_browser.mjs
 */

import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import fs from "node:fs";
import http from "node:http";
import { createRequire } from "node:module";
import os from "node:os";
import path from "node:path";
import zlib from "node:zlib";
import { fileURLToPath } from "node:url";

const require = createRequire(import.meta.url);

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const REPO_ROOT = path.resolve(__dirname, "..", "..");
const APP_DIR = path.join(REPO_ROOT, "app");
const SHOT_DIR = path.join(REPO_ROOT, "reports", "ui_screenshots");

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
  ".svg": "image/svg+xml",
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

function encodePng(width, height, raw) {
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

function createSyntheticFundusPng(width = 320, height = 240) {
  const raw = Buffer.alloc(height * (1 + width * 3));
  const cy = height / 2;
  const cx = width / 2;
  const r = Math.min(width, height) * 0.42;

  for (let y = 0; y < height; y++) {
    const rowStart = y * (1 + width * 3);
    raw[rowStart] = 0;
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
  return encodePng(width, height, raw);
}

function createNoisyRetakePng(width = 320, height = 240) {
  const raw = Buffer.alloc(height * (1 + width * 3));
  const cy = height / 2;
  const cx = width / 2;
  const r = Math.min(width, height) * 0.42;
  let rng = 1337;
  const nextRand = () => {
    rng = (rng * 1664525 + 1013904223) >>> 0;
    return (rng / 0xffffffff) - 0.5;
  };
  for (let y = 0; y < height; y++) {
    const rowStart = y * (1 + width * 3);
    raw[rowStart] = 0;
    for (let x = 0; x < width; x++) {
      const px = rowStart + 1 + x * 3;
      if (Math.hypot(x - cx, y - cy) <= r) {
        const n = Math.round(nextRand() * 90);
        raw[px] = Math.min(255, Math.max(0, 170 + n));
        raw[px + 1] = Math.min(255, Math.max(0, 90 + n));
        raw[px + 2] = Math.min(255, Math.max(0, 45 + Math.floor(n / 2)));
      }
    }
  }
  return encodePng(width, height, raw);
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
  return encodePng(width, height, raw);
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
    try {
      playwright = require("playwright-core");
    } catch {
      console.error("Playwright is not installed. Run: npm install --no-save playwright && npx playwright install chromium");
      process.exit(1);
    }
  }

  fs.mkdirSync(SHOT_DIR, { recursive: true });
  const { server, baseUrl } = await startSubpathServer("/basira-ai");
  const tmpPng = path.join(os.tmpdir(), `basira_e2e_fundus_${process.pid}.png`);
  const tmpBlurPng = path.join(os.tmpdir(), `basira_e2e_blur_${process.pid}.png`);
  const tmpNonEyePng = path.join(os.tmpdir(), `basira_e2e_noneye_${process.pid}.png`);
  const tmpLargeJpg = path.join(os.tmpdir(), `basira_e2e_4000x3000_exif6_${process.pid}.jpg`);
  fs.writeFileSync(tmpPng, createSyntheticFundusPng(320, 240));
  fs.writeFileSync(tmpBlurPng, createNoisyRetakePng(320, 240));
  fs.writeFileSync(tmpNonEyePng, createNonEyePng(320, 240));
  execFileSync("python", [
    "-c",
    `
import sys, numpy as np
from PIL import Image
w, h = 4000, 3000
arr = np.zeros((h, w, 3), dtype=np.uint8)
yy, xx = np.ogrid[:h, :w]
mask = (xx - w // 2) ** 2 + (yy - h // 2) ** 2 <= int(min(h, w) * 0.42) ** 2
arr[..., 0] = np.where(mask, 175, 0)
arr[..., 1] = np.where(mask, 95, 0)
arr[..., 2] = np.where(mask, 50, 0)
im = Image.fromarray(arr, mode="RGB")
exif = im.getexif()
exif[0x0112] = 6  # Orientation = 6 (90 CW)
im.save(sys.argv[1], format="JPEG", quality=85, exif=exif.tobytes())
`,
    tmpLargeJpg,
  ]);

  const launchOpts = { headless: true };
  if (process.env.PLAYWRIGHT_EXECUTABLE_PATH) {
    launchOpts.executablePath = process.env.PLAYWRIGHT_EXECUTABLE_PATH;
  } else if (process.platform === "win32") {
    const winChrome = "C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe";
    if (fs.existsSync(winChrome)) launchOpts.executablePath = winChrome;
  }
  const browser = await playwright.chromium.launch(launchOpts);
  try {
    const context = await browser.newContext({ viewport: { width: 390, height: 844 } });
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

    // 1. Load under /basira-ai/ and capture 4 splash frames (~6s timeline)
    await page.goto(baseUrl, { waitUntil: "domcontentloaded" });
    const splashVisible = await page.isVisible("#splashScreen");
    assert.equal(splashVisible, true, "Splash screen must appear on launch");
    const splashDelaysMs = [500, 1500, 1800, 1100];
    for (let i = 1; i <= 4; i++) {
      await page.waitForTimeout(splashDelaysMs[i - 1]);
      await page.screenshot({ path: path.join(SHOT_DIR, `splash_frame_${i}.png`) });
    }

    // Wait for splash to finish -> lands on "How it works" instructions screen
    await page.waitForFunction(
      () => {
        const sp = document.getElementById("splashScreen");
        const inst = document.getElementById("instructionsSection");
        return sp && sp.classList.contains("is-done") && inst && !inst.classList.contains("hidden");
      },
      { timeout: 60000 }
    );
    await page.screenshot({ path: path.join(SHOT_DIR, "instructions_en.png") });
    await page.click("#langToggle");
    const instDirUr = await page.evaluate(() => document.documentElement.dir);
    assert.equal(instDirUr, "rtl", "Instructions screen must switch to RTL in Urdu");
    await page.screenshot({ path: path.join(SHOT_DIR, "instructions_ur.png") });
    await page.click("#langToggle");

    // Click Continue -> upload screen, wait for model session ready
    await page.click("#instructionsContinueBtn");
    await page.waitForFunction(
      () => {
        const up = document.getElementById("uploadFlow");
        const lbl = document.getElementById("captureLabel");
        return up && !up.classList.contains("hidden") && lbl && !lbl.classList.contains("disabled");
      },
      { timeout: 60000 }
    );
    const onlineStatus = await page.textContent("#runtimeStatus");
    assert.ok(onlineStatus && onlineStatus.includes("Ready"), `Unexpected status: ${onlineStatus}`);
    await page.screenshot({ path: path.join(SHOT_DIR, "home_en.png") });
    await page.click("#langToggle");
    await page.screenshot({ path: path.join(SHOT_DIR, "home_ur.png") });
    await page.click("#langToggle");

    // 1b. Open "Install on your phone" card from upload screen (EN + UR)
    await page.click("#openInstallFromHomeBtn");
    await page.waitForFunction(
      () => !document.getElementById("installCard").classList.contains("hidden"),
      { timeout: 10000 }
    );
    await page.screenshot({ path: path.join(SHOT_DIR, "install_en.png") });
    await page.click("#langToggle");
    await page.screenshot({ path: path.join(SHOT_DIR, "install_ur.png") });
    await page.click("#langToggle");
    await page.click("#installCloseBtn");
    await page.waitForFunction(
      () => !document.getElementById("uploadFlow").classList.contains("hidden"),
      { timeout: 10000 }
    );

    // Wait for Service Worker precache
    await page.evaluate(async () => {
      if ("serviceWorker" in navigator) {
        await navigator.serviceWorker.ready;
      }
    });

    // 2. Upload synthetic fundus image (EN)
    await page.setInputFiles("#fileInput", tmpPng);
    await page.waitForFunction(
      () => !document.getElementById("resultSection").classList.contains("hidden"),
      { timeout: 60000 }
    );
    const discOnline = await page.textContent("#disclaimerText");
    assert.ok(discOnline && discOnline.toLowerCase().includes("not a medical device"));
    await page.screenshot({ path: path.join(SHOT_DIR, "result_fundus_en.png") });

    // Toggle Urdu & capture Urdu result + home
    await page.click("#langToggle");
    await page.screenshot({ path: path.join(SHOT_DIR, "result_fundus_ur.png") });
    await page.click("#langToggle");

    // 3. Upload blurry/flat fundus (Retake notice)
    await page.setInputFiles("#fileInput", tmpBlurPng);
    await page.waitForFunction(
      () => !document.getElementById("retakeBox").classList.contains("hidden"),
      { timeout: 60000 }
    );
    await page.screenshot({ path: path.join(SHOT_DIR, "retake_en.png") });
    await page.click("#langToggle");
    await page.screenshot({ path: path.join(SHOT_DIR, "retake_ur.png") });
    await page.click("#langToggle");

    // 4. Upload non-eye image -> soft warning in warn mode + "Show result anyway" -> "Unverified input"
    await page.setInputFiles("#fileInput", tmpNonEyePng);
    await page.waitForFunction(
      () => {
        const warn = document.getElementById("retinalWarnBox");
        return warn && !warn.classList.contains("hidden");
      },
      { timeout: 60000 }
    );
    const warnBody = await page.textContent("#retinalWarnBody");
    const screeningHidden = await page.evaluate(() =>
      document.getElementById("screeningBox").classList.contains("hidden")
    );
    assert.ok(warnBody.includes("doesn't look like a retinal fundus photograph"));
    assert.equal(screeningHidden, true);
    await page.screenshot({ path: path.join(SHOT_DIR, "not_retinal_en.png") });
    await page.click("#langToggle");
    await page.screenshot({ path: path.join(SHOT_DIR, "not_retinal_ur.png") });
    await page.click("#langToggle");

    await page.click("#showAnywayBtn");
    await page.waitForFunction(
      () => !document.getElementById("screeningBox").classList.contains("hidden"),
      { timeout: 60000 }
    );
    const unverifiedVisible = await page.evaluate(
      () => !document.getElementById("unverifiedBadge").classList.contains("hidden")
    );
    const unverifiedText = await page.textContent("#unverifiedBadge");
    assert.equal(unverifiedVisible, true);
    assert.equal(unverifiedText, "Unverified input");

    // 4b. Upload 4000x3000 JPEG with EXIF Orientation=6 and assert result or error appears in < 10s
    const tLarge0 = Date.now();
    await page.setInputFiles("#fileInput", tmpLargeJpg);
    await page.waitForFunction(
      () =>
        !document.getElementById("resultSection").classList.contains("hidden") ||
        !document.getElementById("errorBanner").classList.contains("hidden"),
      { timeout: 10000 }
    );
    const largeElapsedMs = Date.now() - tLarge0;
    assert.ok(largeElapsedMs < 10000, `4000x3000 EXIF-6 took ${largeElapsedMs} ms (>= 10000 ms)`);
    console.log(`[PASS] 4000x3000 EXIF-6 JPEG processed in ${largeElapsedMs} ms (< 10000 ms).`);

    assert.equal(consoleErrors.length, 0, `Console errors online: ${consoleErrors.join("; ")}`);
    assert.equal(pageErrors.length, 0, `Page errors online: ${pageErrors.join("; ")}`);
    assert.equal(badResponses.length, 0, `HTTP >=400 responses online: ${badResponses.join("; ")}`);
    console.log("[PASS] Online /basira-ai/ splash, EN/UR UI states, and screenshots verified.");

    // 5. Offline reload with network blocked (splash -> instructions -> Continue -> upload)
    await context.setOffline(true);
    await page.reload({ waitUntil: "domcontentloaded" });
    await page.waitForFunction(
      () => {
        const sp = document.getElementById("splashScreen");
        const inst = document.getElementById("instructionsSection");
        return sp && sp.classList.contains("is-done") && inst && !inst.classList.contains("hidden");
      },
      { timeout: 60000 }
    );
    await page.click("#instructionsContinueBtn");
    await page.waitForFunction(
      () => {
        const lbl = document.getElementById("captureLabel");
        const gal = document.getElementById("galleryLabel");
        return lbl && !lbl.classList.contains("disabled") && gal && !gal.classList.contains("disabled");
      },
      { timeout: 60000 }
    );
    const inputAttrs = await page.evaluate(() => ({
      cameraCapture: document.getElementById("cameraInput")?.getAttribute("capture"),
      galleryCapture: document.getElementById("fileInput")?.getAttribute("capture"),
    }));
    assert.equal(inputAttrs.cameraCapture, "environment");
    assert.equal(inputAttrs.galleryCapture, null);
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
    for (const p of [tmpPng, tmpBlurPng, tmpNonEyePng, tmpLargeJpg]) {
      if (fs.existsSync(p)) fs.unlinkSync(p);
    }
  }
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
