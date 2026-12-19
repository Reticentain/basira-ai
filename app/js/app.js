/**
 * app/js/app.js
 * =============
 * Offline PWA controller for Basira AI:
 *   - Registers Service Worker (./sw.js)
 *   - Loads ./model/model_card.json and ./model/model.onnx (vendored ORT WASM, no CDN)
 *   - Runs Stage-1 OpenCV.js preprocessing matching Python
 *   - Runs on-device 5% Quality Gate (sharpness, brightness, noise_sigma)
 *   - If rejected: displays "please retake the photo" and hides screening result
 *   - If accepted: runs ONNX inference, Platt calibration, threshold decision,
 *     and optional feature activation overlay
 *   - Supports English (LTR) and Urdu (RTL, Noto Nastaliq Urdu) toggle
 */

(function () {
  "use strict";

  const ANDROID_APK_URL =
    "https://github.com/centralmycee-code/basira-ai/releases/download/apk-latest/basira-ai.apk";

  const state = {
    lang: "en",
    cv: null,
    session: null,
    sessionError: null,
    modelMissing: false,
    modelCard: null,
    lastPreprocessedRgb: null,
    lastFeatures: null,
    lastFeatureShape: null,
    lastResult: null,
    splashShown: false,
    splashSkipEnabled: false,
    deferredInstallPrompt: null,
    installReturnView: "instructions",
    pendingWarnInference: null,
    pendingWarnResult: null,
  };

  function isStandaloneInstalled() {
    const standaloneMedia =
      window.matchMedia && window.matchMedia("(display-mode: standalone)").matches;
    return Boolean(standaloneMedia || window.navigator.standalone === true || window.Capacitor);
  }

  function isIosDevice() {
    const ua = navigator.userAgent || "";
    const iOSUA = /iPad|iPhone|iPod/.test(ua);
    const iPadOS = navigator.platform === "MacIntel" && navigator.maxTouchPoints > 1;
    return iOSUA || iPadOS;
  }

  function updateInstallVisibility() {
    const installed = isStandaloneInstalled();
    const btnInst = el("openInstallFromInstBtn");
    const btnHome = el("openInstallFromHomeBtn");
    const card = el("installCard");
    if (btnInst) btnInst.classList.toggle("hidden", installed);
    if (btnHome) btnHome.classList.toggle("hidden", installed);
    if (installed && card) card.classList.add("hidden");

    const apkBlock = el("installApkBlock");
    if (apkBlock) {
      const hideApk = Boolean(window.Capacitor) || isIosDevice();
      apkBlock.classList.toggle("hidden", hideApk);
    }

    const promptBtn = el("androidInstallBtn");
    if (promptBtn) {
      promptBtn.classList.toggle("hidden", installed || !state.deferredInstallPrompt);
    }
  }

  function showInstallCard(fromView) {
    if (isStandaloneInstalled()) return;
    state.installReturnView = fromView === "upload" ? "upload" : "instructions";
    const inst = el("instructionsSection");
    const up = el("uploadFlow");
    const card = el("installCard");
    if (inst) inst.classList.add("hidden");
    if (up) up.classList.add("hidden");
    if (card) card.classList.remove("hidden");
    updateInstallVisibility();
  }

  function closeInstallCard() {
    const card = el("installCard");
    if (card) card.classList.add("hidden");
    if (state.installReturnView === "upload") {
      showUploadScreen();
    } else {
      showInstructionsScreen();
    }
  }

  function dismissSplash(force = false) {
    if (!force && !state.splashSkipEnabled) return;
    const splash = el("splashScreen");
    if (!splash) return;
    splash.classList.add("is-done");
    state.splashShown = true;
  }

  function initSplash() {
    const splash = el("splashScreen");
    if (!splash || state.splashShown) {
      if (splash) splash.classList.add("is-done");
      return;
    }
    state.splashShown = true;
    const reduced = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    if (reduced) {
      state.splashSkipEnabled = true;
    } else {
      setTimeout(() => {
        state.splashSkipEnabled = true;
      }, 1500);
    }
    splash.addEventListener("click", () => dismissSplash(false));
    splash.addEventListener("keydown", (ev) => {
      if (ev.key === "Enter" || ev.key === " " || ev.key === "Escape") {
        dismissSplash(false);
      }
    });
    splash.addEventListener("animationend", (ev) => {
      if (ev.animationName === "splashFadeOut") {
        dismissSplash(true);
      }
    });
    setTimeout(() => dismissSplash(true), reduced ? 2100 : 6100);
  }

  function showInstructionsScreen() {
    const inst = el("instructionsSection");
    const up = el("uploadFlow");
    const card = el("installCard");
    if (inst) inst.classList.remove("hidden");
    if (up) up.classList.add("hidden");
    if (card) card.classList.add("hidden");
  }

  function showUploadScreen() {
    const inst = el("instructionsSection");
    const up = el("uploadFlow");
    const card = el("installCard");
    if (inst) inst.classList.add("hidden");
    if (up) up.classList.remove("hidden");
    if (card) card.classList.add("hidden");
  }

  function setCaptureDisabled(disabled) {
    const cap = el("captureLabel");
    const gal = el("galleryLabel");
    if (cap) cap.classList.toggle("disabled", Boolean(disabled));
    if (gal) gal.classList.toggle("disabled", Boolean(disabled));
  }

  function el(id) {
    return document.getElementById(id);
  }

  function sigmoid(x) {
    return 1.0 / (1.0 + Math.exp(-x));
  }

  function applyLanguage(lang) {
    state.lang = lang === "ur" ? "ur" : "en";
    const s = window.BasiraI18n.STRINGS[state.lang];
    document.documentElement.lang = s.lang;
    document.documentElement.dir = s.dir;

    el("appTitle").textContent = s.appTitle;
    el("appSubtitle").textContent = s.appSubtitle;
    el("langToggle").textContent = s.toggleLabel;
    el("offlineBadge").textContent = s.offlineBadge;
    el("captureLabel").textContent = s.captureButton;
    if (el("galleryLabel")) el("galleryLabel").textContent = s.galleryButton;
    if (el("uploadFundusNote")) el("uploadFundusNote").textContent = s.uploadFundusNote;
    if (el("retinalWarnTitle")) el("retinalWarnTitle").textContent = s.retinalWarnTitle;
    if (el("retinalWarnBody")) el("retinalWarnBody").textContent = s.retinalWarnBody;
    if (el("showAnywayBtn")) el("showAnywayBtn").textContent = s.showAnywayBtn;
    if (el("unverifiedBadge")) el("unverifiedBadge").textContent = s.unverifiedBadge;
    el("customModelLabel").textContent = s.loadCustomModel;
    el("analyzingText").textContent = s.analyzing;
    el("retakeTitle").textContent = s.retakeTitle;
    el("retakeBody").textContent = s.retakeBody;
    el("latencySummary").textContent = s.latencySummary;
    el("riskLabel").textContent = s.riskLabel;
    el("thresholdLabel").textContent = s.thresholdLabel;
    el("lblSharpness").textContent = s.sharpness;
    el("lblBrightness").textContent = s.brightness;
    el("lblNoise").textContent = s.noise;
    el("camToggleLabel").textContent = s.camToggle;
    el("disclaimerTitle").textContent = s.disclaimerTitle;
    el("disclaimerText").textContent = s.disclaimerText;
    if (el("splashSkipHint")) el("splashSkipHint").textContent = s.splashSkip;
    if (el("splashUrduName")) {
      el("splashUrduName").classList.toggle("hidden", state.lang !== "ur");
    }

    if (el("instTitle")) {
      el("instTitle").textContent = s.instTitle;
      el("instWhatTitle").textContent = s.instWhatTitle;
      el("instWhatBody").textContent = s.instWhatBody;
      el("instPhotoTitle").textContent = s.instPhotoTitle;
      el("instPhotoBody").textContent = s.instPhotoBody;
      el("instStepsTitle").textContent = s.instStepsTitle;
      el("instStep1").textContent = s.instStep1;
      el("instStep2").textContent = s.instStep2;
      el("instStep3").textContent = s.instStep3;
      el("instResultTitle").textContent = s.instResultTitle;
      const cal = state.modelCard?.calibration || {};
      const thrStr = cal.operating_threshold != null ? Number(cal.operating_threshold).toFixed(4) : "—";
      const specStr = cal.target_specificity != null ? String(Math.round(Number(cal.target_specificity) * 100)) : "90";
      el("instResultBody").textContent = s.instResultTemplate
        .replace("{threshold}", thrStr)
        .replace("{spec}", specStr);
      el("instLimitsTitle").textContent = s.instLimitsTitle;
      el("instLimitsBody").textContent = s.instLimitsBody;
      el("instructionsContinueBtn").textContent = s.instContinue;
      el("openInstructionsBtn").textContent = s.howItWorksLink;
    }

    if (el("installTitle")) {
      el("installTitle").textContent = s.installTitle;
      el("installOfflineNote").textContent = s.installOfflineNote;
      el("androidInstallBtn").textContent = s.installButton;
      if (el("installApkTitle")) el("installApkTitle").textContent = s.installApkTitle;
      if (el("androidApkBtn")) {
        el("androidApkBtn").textContent = s.installApkButton;
        el("androidApkBtn").href = ANDROID_APK_URL;
      }
      if (el("installApkNote")) el("installApkNote").textContent = s.installApkNote;
      el("installAndroidTitle").textContent = s.installAndroidTitle;
      el("installIphoneTitle").textContent = s.installIphoneTitle;
      el("installCloseBtn").textContent = s.installClose;
      if (el("openInstallFromInstBtn")) el("openInstallFromInstBtn").textContent = s.installLink;
      if (el("openInstallFromHomeBtn")) el("openInstallFromHomeBtn").textContent = s.installLink;

      const fillSteps = (listId, steps) => {
        const ol = el(listId);
        if (!ol) return;
        ol.innerHTML = "";
        for (const step of steps) {
          const li = document.createElement("li");
          li.textContent = step;
          ol.appendChild(li);
        }
      };
      fillSteps("installApkSteps", s.installApkSteps);
      fillSteps("installAndroidSteps", s.installAndroidSteps);
      fillSteps("installIphoneSteps", s.installIphoneSteps);
      updateInstallVisibility();
    }

    if (state.session) {
      el("runtimeStatus").textContent = s.statusReady;
    } else if (state.sessionError) {
      el("runtimeStatus").textContent = `${s.statusSessionError}: ${state.sessionError}`;
    } else if (state.modelMissing) {
      el("runtimeStatus").textContent = s.statusNoModel;
    } else {
      el("runtimeStatus").textContent = s.statusLoading;
    }

    if (state.lastResult) {
      renderResult(state.lastResult);
    }
  }

  function drawRgbToCanvas(rgbUint8, size, overlayHeatmap = null) {
    const canvas = el("previewCanvas");
    canvas.width = size;
    canvas.height = size;
    const ctx = canvas.getContext("2d");
    const imgData = ctx.createImageData(size, size);
    const dst = imgData.data;

    for (let i = 0; i < size * size; i++) {
      const b3 = i * 3;
      const b4 = i * 4;
      let r = rgbUint8[b3];
      let g = rgbUint8[b3 + 1];
      let b = rgbUint8[b3 + 2];

      const insideRetina = r > 0 || g > 0 || b > 0;
      if (overlayHeatmap && insideRetina) {
        const h = overlayHeatmap[i];
        const hr = Math.min(255, Math.round(255 * Math.max(0, 1.5 - Math.abs(4 * h - 3))));
        const hg = Math.min(255, Math.round(255 * Math.max(0, 1.5 - Math.abs(4 * h - 2))));
        const hb = Math.min(255, Math.round(255 * Math.max(0, 1.5 - Math.abs(4 * h - 1))));
        r = Math.round(0.6 * r + 0.4 * hr);
        g = Math.round(0.6 * g + 0.4 * hg);
        b = Math.round(0.6 * b + 0.4 * hb);
      }

      dst[b4] = r;
      dst[b4 + 1] = g;
      dst[b4 + 2] = b;
      dst[b4 + 3] = 255;
    }
    ctx.putImageData(imgData, 0, 0);
  }

  function buildFeatureOverlay(features, featShape, targetSize) {
    if (!features || !featShape || featShape.length < 4) return null;
    const [, C, fh, fw] = featShape;
    const spatialN = fh * fw;
    const coarse = new Float32Array(spatialN);
    let minV = Infinity;
    let maxV = -Infinity;

    for (let p = 0; p < spatialN; p++) {
      let sum = 0;
      for (let c = 0; c < C; c++) {
        const v = features[c * spatialN + p];
        if (v > 0) sum += v;
      }
      const val = sum / C;
      coarse[p] = val;
      if (val < minV) minV = val;
      if (val > maxV) maxV = val;
    }

    const norm = new Float32Array(targetSize * targetSize);
    const denom = maxV > minV ? maxV - minV : 1.0;
    for (let y = 0; y < targetSize; y++) {
      const sy = Math.min(fh - 1, Math.floor((y / targetSize) * fh));
      for (let x = 0; x < targetSize; x++) {
        const sx = Math.min(fw - 1, Math.floor((x / targetSize) * fw));
        norm[y * targetSize + x] = (coarse[sy * fw + sx] - minV) / denom;
      }
    }
    return norm;
  }

  function renderRetinalReasons(listEl, reasons, s) {
    const retinalReasonMap = {
      retina_fill_fraction: s.reasonFill,
      mean_brightness: s.reasonDark,
      rg_ratio: s.reasonColorRg,
      rb_ratio: s.reasonColorRb,
      corner_black_fraction: s.reasonCornerBlack,
      feature_ood: s.reasonFeatureOod,
      feature_probe: s.reasonFeatureProbe,
    };
    listEl.innerHTML = "";
    for (const r of reasons || []) {
      const li = document.createElement("li");
      li.textContent = retinalReasonMap[r] || r;
      listEl.appendChild(li);
    }
  }

  function renderResult(res) {
    state.lastResult = res;
    const s = window.BasiraI18n.STRINGS[state.lang];
    el("resultSection").classList.remove("hidden");

    el("valSharpness").textContent = res.quality.metrics.sharpness.toFixed(1);
    el("valBrightness").textContent = res.quality.metrics.mean_brightness.toFixed(1);
    el("valNoise").textContent = res.quality.metrics.noise_sigma.toFixed(2);

    const warnBox = el("retinalWarnBox");

    if (res.nonRetinal) {
      el("retakeBox").classList.remove("hidden");
      if (warnBox) warnBox.classList.add("hidden");
      el("screeningBox").classList.add("hidden");
      el("retakeTitle").textContent = s.notRetinalTitle;
      el("retakeBody").textContent = s.notRetinalBody;
      renderRetinalReasons(el("retakeReasons"), res.retinalCheck?.reasons, s);
    } else if (res.quality.rejected) {
      el("retakeBox").classList.remove("hidden");
      if (warnBox) warnBox.classList.add("hidden");
      el("screeningBox").classList.add("hidden");
      el("retakeTitle").textContent = s.retakeTitle;
      el("retakeBody").textContent = s.retakeBody;
      const reasonMap = {
        noise: s.reasonNoise,
        blur: s.reasonBlur,
        brightness: s.reasonBrightness,
        contrast: s.reasonContrast,
        framing: s.reasonFraming,
        composite: s.reasonComposite,
      };
      const list = el("retakeReasons");
      list.innerHTML = "";
      for (const r of res.quality.reasons) {
        const li = document.createElement("li");
        li.textContent = reasonMap[r] || r;
        list.appendChild(li);
      }
    } else if (res.retinalWarn && warnBox) {
      el("retakeBox").classList.add("hidden");
      warnBox.classList.remove("hidden");
      el("screeningBox").classList.add("hidden");
      el("retinalWarnTitle").textContent = s.retinalWarnTitle;
      el("retinalWarnBody").textContent = s.retinalWarnBody;
      el("showAnywayBtn").textContent = s.showAnywayBtn;
      renderRetinalReasons(el("retinalWarnReasons"), res.retinalCheck?.reasons, s);
    } else {
      el("retakeBox").classList.add("hidden");
      if (warnBox) warnBox.classList.add("hidden");
      el("screeningBox").classList.remove("hidden");

      const pill = el("decisionPill");
      el("decisionText").textContent = res.refer ? s.resultRefer : s.resultNoRefer;
      pill.className = "decision-pill " + (res.refer ? "refer" : "no-refer");
      const unverifiedEl = el("unverifiedBadge");
      if (unverifiedEl) {
        unverifiedEl.textContent = s.unverifiedBadge;
        unverifiedEl.classList.toggle("hidden", !res.unverifiedInput);
      }
      const decIcon = el("decisionIcon");
      if (decIcon) {
        decIcon.innerHTML = res.refer
          ? '<path d="M12 2 L22 20 L2 20 Z" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linejoin="miter"/><line x1="12" y1="9" x2="12" y2="14" stroke="currentColor" stroke-width="2.4"/><rect x="11" y="16" width="2" height="2" fill="currentColor"/>'
          : '<rect x="3" y="3" width="18" height="18" fill="none" stroke="currentColor" stroke-width="2.2"/><polyline points="7,12 10.5,15.5 17,8.5" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="square"/>';
      }

      el("riskValue").textContent = (res.riskProb * 100.0).toFixed(1) + "%";
      el("thresholdVal").textContent = res.threshold.toFixed(4);

      if (state.lastFeatures) {
        el("camRow").classList.remove("hidden");
      } else {
        el("camRow").classList.add("hidden");
      }
    }

    if (res.timing) {
      const t = res.timing;
      el("latencyDetails").classList.remove("hidden");
      el("latencyText").textContent =
        `${s.latencyTotal}: ${t.totalMs.toFixed(1)} ms (` +
        `${s.latencyPreprocess}: ${t.preprocessMs.toFixed(1)} ms, ` +
        `${s.latencyQualityGate}: ${t.qualityGateMs.toFixed(1)} ms, ` +
        `${s.latencyInference}: ${t.inferenceMs.toFixed(1)} ms)`;
    } else {
      el("latencyDetails").classList.add("hidden");
    }
  }

  const MAX_DECODE_SIDE = 1024;

  function showErrorBanner(title, message) {
    const banner = el("errorBanner");
    if (!banner) return;
    el("errorBannerTitle").textContent = title;
    el("errorBannerText").textContent = message;
    banner.classList.remove("hidden");
  }

  function hideErrorBanner() {
    const banner = el("errorBanner");
    if (banner) banner.classList.add("hidden");
  }

  async function decodeImageFileToRgba(file) {
    const bitmap = await createImageBitmap(file);
    let dstW = bitmap.width;
    let dstH = bitmap.height;
    const longest = Math.max(dstW, dstH);
    if (longest > MAX_DECODE_SIDE && longest > 0) {
      const scale = MAX_DECODE_SIDE / longest;
      dstW = Math.max(1, Math.round(dstW * scale));
      dstH = Math.max(1, Math.round(dstH * scale));
    }
    const canvas = document.createElement("canvas");
    canvas.width = dstW;
    canvas.height = dstH;
    const ctx = canvas.getContext("2d", { willReadFrequently: true });
    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = "high";
    ctx.drawImage(bitmap, 0, 0, dstW, dstH);
    const imgData = ctx.getImageData(0, 0, dstW, dstH);
    if (bitmap.close) bitmap.close();
    return { data: new Uint8Array(imgData.data.buffer), width: imgData.width, height: imgData.height };
  }

  function getRetinalCheckMode(card) {
    const raw = String(card?.retinal_check_mode || card?.retinal_check?.mode || "warn").toLowerCase();
    return raw === "block" || raw === "warn" || raw === "off" ? raw : "warn";
  }

  async function runModelInference(rgbPreprocessed, size, card) {
    const tInfStart = performance.now();
    const tensorData = window.BasiraPreprocess.toTensorAndNormalize(
      rgbPreprocessed,
      size,
      card.input.mean,
      card.input.std
    );
    const inputName = state.session.inputNames[0];
    const ortTensor = new window.ort.Tensor("float32", tensorData, [1, 3, size, size]);
    const outputs = await state.session.run({ [inputName]: ortTensor });

    const logitName = state.session.outputNames[0];
    const rawLogit = Number(outputs[logitName].data[0]);

    if (state.session.outputNames.length >= 2) {
      const featOut = outputs[state.session.outputNames[1]];
      state.lastFeatures = Float32Array.from(featOut.data);
      state.lastFeatureShape = featOut.dims;
    } else {
      state.lastFeatures = null;
      state.lastFeatureShape = null;
    }

    const cal = card.calibration || { slope: 1.0, intercept: 0.0, operating_threshold: 0.2785 };
    const riskProb = sigmoid(cal.slope * rawLogit + cal.intercept);
    const threshold = Number(cal.operating_threshold);
    const refer = riskProb >= threshold;
    return {
      rawLogit,
      riskProb,
      threshold,
      refer,
      inferenceMs: performance.now() - tInfStart,
    };
  }

  async function processFile(file) {
    if (!file) return;
    const s = window.BasiraI18n.STRINGS[state.lang];
    if (!state.cv || !state.session || !state.modelCard) {
      showErrorBanner(s.errorTitle, s.errorNotReady);
      return;
    }

    hideErrorBanner();
    state.pendingWarnInference = null;
    state.pendingWarnResult = null;
    el("loadingCard").classList.remove("hidden");
    el("resultSection").classList.add("hidden");
    el("camToggle").checked = false;

    try {
      const tStart = performance.now();
      const raw = await decodeImageFileToRgba(file);
      const card = state.modelCard;
      const size = card.input.size || 256;
      const prep = card.preprocessing || {};

      // Stage 1: identical crop, pad, resize, CLAHE, and background zeroing
      const rgbPreprocessed = window.BasiraPreprocess.cropAndEnhance(
        state.cv,
        raw.data,
        raw.width,
        raw.height,
        4,
        {
          size,
          applyClahe: prep.apply_clahe !== false,
          claheClipLimit: prep.clahe_clip_limit ?? 2.0,
          claheTileGrid: prep.clahe_tile_grid ?? [8, 8],
          tol: prep.border_crop_tol ?? 10,
        }
      );

      state.lastPreprocessedRgb = rgbPreprocessed;
      drawRgbToCanvas(rgbPreprocessed, size, null);
      const tPrepEnd = performance.now();
      const preprocessMs = tPrepEnd - tStart;

      // Retinal check & Quality Gate (5% tier from model_card.json)
      const tGateStart = performance.now();
      const qMetrics = window.BasiraQualityGate.computeImageQualityMetrics(
        state.cv,
        rgbPreprocessed,
        size,
        true
      );
      const retinalMode = getRetinalCheckMode(card);
      const retinalCheck =
        retinalMode === "off"
          ? { rejected: false, reasons: [] }
          : window.BasiraQualityGate.evaluateRetinalCheck(qMetrics, card.retinal_check);
      const qGate = window.BasiraQualityGate.evaluateQualityGate(qMetrics, card.quality_gate);
      const tGateEnd = performance.now();
      const qualityGateMs = tGateEnd - tGateStart;

      if (retinalMode === "block" && retinalCheck.rejected) {
        state.lastFeatures = null;
        state.lastFeatureShape = null;
        const timing = {
          preprocessMs,
          qualityGateMs,
          inferenceMs: 0,
          totalMs: performance.now() - tStart,
        };
        console.log("[Basira Latency]", timing);
        renderResult({
          quality: qGate,
          retinalCheck,
          nonRetinal: true,
          rejected: true,
          timing,
        });
        return;
      }

      if (qGate.rejected) {
        state.lastFeatures = null;
        state.lastFeatureShape = null;
        const timing = {
          preprocessMs,
          qualityGateMs,
          inferenceMs: 0,
          totalMs: performance.now() - tStart,
        };
        console.log("[Basira Latency]", timing);
        renderResult({
          quality: qGate,
          retinalCheck,
          nonRetinal: false,
          rejected: true,
          timing,
        });
        return;
      }

      if (retinalMode === "warn" && retinalCheck.rejected) {
        state.lastFeatures = null;
        state.lastFeatureShape = null;
        const timing = {
          preprocessMs,
          qualityGateMs,
          inferenceMs: 0,
          totalMs: performance.now() - tStart,
        };
        state.pendingWarnInference = {
          rgbPreprocessed,
          size,
          card,
          qGate,
          retinalCheck,
          preprocessMs,
          qualityGateMs,
        };
        console.log("[Basira Latency]", timing);
        renderResult({
          quality: qGate,
          retinalCheck,
          retinalWarn: true,
          nonRetinal: false,
          rejected: false,
          timing,
        });
        return;
      }

      // Stage 2: Normalize to NCHW float32 tensor & run inference
      const inf = await runModelInference(rgbPreprocessed, size, card);

      // Stage-2 Retinal Checks: Mahalanobis FeatureOOD + supervised FeatureProbe on pooled last_features
      if (retinalMode !== "off") {
        const oodRes = window.BasiraQualityGate.evaluateFeatureOOD(
          state.lastFeatures,
          state.lastFeatureShape,
          card.retinal_check?.feature_ood
        );
        const probeRes = window.BasiraQualityGate.evaluateFeatureProbe(
          state.lastFeatures,
          state.lastFeatureShape,
          card.feature_probe || card.retinal_check?.feature_probe
        );

        if (oodRes.rejected || probeRes.rejected) {
          const combinedReasons = [
            ...(oodRes.reasons || []),
            ...(probeRes.reasons || []),
          ];
          const timing = {
            preprocessMs,
            qualityGateMs,
            inferenceMs: inf.inferenceMs,
            totalMs: performance.now() - tStart,
          };
          console.log("[Basira Latency]", timing);

          if (retinalMode === "block") {
            state.lastFeatures = null;
            state.lastFeatureShape = null;
            renderResult({
              quality: qGate,
              retinalCheck: {
                rejected: true,
                message: "Not a retinal image",
                reasons: combinedReasons,
              },
              nonRetinal: true,
              rejected: true,
              timing,
            });
            return;
          }

          const warnRetinal = {
            rejected: true,
            message: "Non-retinal image warning",
            reasons: combinedReasons,
          };
          state.pendingWarnResult = {
            quality: qGate,
            retinalCheck: warnRetinal,
            nonRetinal: false,
            unverifiedInput: true,
            rawLogit: inf.rawLogit,
            riskProb: inf.riskProb,
            threshold: inf.threshold,
            refer: inf.refer,
            timing,
          };
          renderResult({
            quality: qGate,
            retinalCheck: warnRetinal,
            retinalWarn: true,
            nonRetinal: false,
            rejected: false,
            timing,
          });
          return;
        }
      }

      const timing = {
        preprocessMs,
        qualityGateMs,
        inferenceMs: inf.inferenceMs,
        totalMs: performance.now() - tStart,
      };
      console.log("[Basira Latency]", timing);

      renderResult({
        quality: qGate,
        retinalCheck,
        nonRetinal: false,
        unverifiedInput: false,
        rawLogit: inf.rawLogit,
        riskProb: inf.riskProb,
        threshold: inf.threshold,
        refer: inf.refer,
        timing,
      });
    } catch (err) {
      console.error("[Basira] Image processing error:", err);
      showErrorBanner(s.errorTitle, `${s.errorProcessing}: ${err && err.message ? err.message : String(err)}`);
    } finally {
      el("loadingCard").classList.add("hidden");
    }
  }

  async function initRuntime() {
    if ("serviceWorker" in navigator) {
      navigator.serviceWorker.register("./sw.js").catch(() => {});
    }

    el("langToggle").addEventListener("click", () => {
      applyLanguage(state.lang === "en" ? "ur" : "en");
    });

    if (el("instructionsContinueBtn")) {
      el("instructionsContinueBtn").addEventListener("click", showUploadScreen);
    }
    if (el("openInstructionsBtn")) {
      el("openInstructionsBtn").addEventListener("click", showInstructionsScreen);
    }
    if (el("openInstallFromInstBtn")) {
      el("openInstallFromInstBtn").addEventListener("click", () => showInstallCard("instructions"));
    }
    if (el("openInstallFromHomeBtn")) {
      el("openInstallFromHomeBtn").addEventListener("click", () => showInstallCard("upload"));
    }
    if (el("installCloseBtn")) {
      el("installCloseBtn").addEventListener("click", closeInstallCard);
    }
    if (el("androidInstallBtn")) {
      el("androidInstallBtn").addEventListener("click", async () => {
        if (!state.deferredInstallPrompt) return;
        const promptEv = state.deferredInstallPrompt;
        state.deferredInstallPrompt = null;
        await promptEv.prompt();
        if (promptEv.userChoice) {
          await promptEv.userChoice;
        }
        updateInstallVisibility();
      });
    }

    window.addEventListener("beforeinstallprompt", (ev) => {
      ev.preventDefault();
      state.deferredInstallPrompt = ev;
      updateInstallVisibility();
    });
    window.addEventListener("appinstalled", () => {
      state.deferredInstallPrompt = null;
      updateInstallVisibility();
    });
    updateInstallVisibility();

    const onCaptureClick = (ev) => {
      if (!state.cv || !state.session || !state.modelCard) {
        ev.preventDefault();
        const s = window.BasiraI18n.STRINGS[state.lang];
        showErrorBanner(s.errorTitle, s.errorNotReady);
      }
    };
    el("captureLabel").addEventListener("click", onCaptureClick);
    if (el("galleryLabel")) el("galleryLabel").addEventListener("click", onCaptureClick);

    const onImageSelected = (ev) => {
      const f = ev.target.files && ev.target.files[0];
      if (f) processFile(f);
      ev.target.value = "";
    };
    if (el("cameraInput")) el("cameraInput").addEventListener("change", onImageSelected);
    el("fileInput").addEventListener("change", onImageSelected);

    if (el("showAnywayBtn")) {
      el("showAnywayBtn").addEventListener("click", async () => {
        if (state.pendingWarnResult) {
          const res = state.pendingWarnResult;
          state.pendingWarnResult = null;
          renderResult(res);
          return;
        }
        if (!state.pendingWarnInference) return;
        const pending = state.pendingWarnInference;
        state.pendingWarnInference = null;
        el("loadingCard").classList.remove("hidden");
        try {
          const inf = await runModelInference(pending.rgbPreprocessed, pending.size, pending.card);
          const timing = {
            preprocessMs: pending.preprocessMs,
            qualityGateMs: pending.qualityGateMs,
            inferenceMs: inf.inferenceMs,
            totalMs: pending.preprocessMs + pending.qualityGateMs + inf.inferenceMs,
          };
          console.log("[Basira Latency]", timing);
          renderResult({
            quality: pending.qGate,
            retinalCheck: pending.retinalCheck,
            nonRetinal: false,
            unverifiedInput: true,
            rawLogit: inf.rawLogit,
            riskProb: inf.riskProb,
            threshold: inf.threshold,
            refer: inf.refer,
            timing,
          });
        } catch (err) {
          const s = window.BasiraI18n.STRINGS[state.lang];
          console.error("[Basira] Inference error after warning override:", err);
          showErrorBanner(s.errorTitle, `${s.errorProcessing}: ${err && err.message ? err.message : String(err)}`);
        } finally {
          el("loadingCard").classList.add("hidden");
        }
      });
    }

    el("camToggle").addEventListener("change", (ev) => {
      if (!state.lastPreprocessedRgb || !state.modelCard) return;
      const size = state.modelCard.input.size || 256;
      if (ev.target.checked && state.lastFeatures) {
        const overlay = buildFeatureOverlay(state.lastFeatures, state.lastFeatureShape, size);
        drawRgbToCanvas(state.lastPreprocessedRgb, size, overlay);
      } else {
        drawRgbToCanvas(state.lastPreprocessedRgb, size, null);
      }
    });

    el("onnxInput").addEventListener("change", async (ev) => {
      const f = ev.target.files && ev.target.files[0];
      if (!f) return;
      try {
        const buf = await f.arrayBuffer();
        state.session = await window.ort.InferenceSession.create(new Uint8Array(buf), {
          executionProviders: ["wasm"],
        });
        state.sessionError = null;
        state.modelMissing = false;
        setCaptureDisabled(false);
      } catch (err) {
        console.error("[Basira] Failed to load custom ONNX model:", err);
        state.session = null;
        state.sessionError = err && err.message ? err.message : String(err);
        setCaptureDisabled(true);
      }
      applyLanguage(state.lang);
    });

    setCaptureDisabled(true);
    applyLanguage("en");

    // 1. Resolve vendored OpenCV.js
    state.cv = await window.BasiraPreprocess.resolveOpenCV(window.cv);

    // 2. Load model_card.json
    const cardResp = await fetch("./model/model_card.json");
    state.modelCard = await cardResp.json();

    // 3. Configure vendored ONNXRuntime Web WASM (absolute URL from document.baseURI for subpath hosting)
    window.ort.env.wasm.wasmPaths = new URL("./vendor/ort/", document.baseURI).href;
    window.ort.env.wasm.numThreads = 1;

    try {
      const recPath = state.modelCard?.model?.app_model_path
        ? "./" + state.modelCard.model.app_model_path.replace(/^\.?\//, "")
        : state.modelCard?.model?.recommended_file
          ? `./model/${state.modelCard.model.recommended_file}`
          : "./model/model.onnx";
      let modelResp = await fetch(recPath);
      if (!modelResp.ok && recPath !== "./model/model.onnx") {
        modelResp = await fetch("./model/model.onnx");
      }
      if (modelResp.ok) {
        try {
          const modelBuf = await modelResp.arrayBuffer();
          state.session = await window.ort.InferenceSession.create(new Uint8Array(modelBuf), {
            executionProviders: ["wasm"],
          });
          state.sessionError = null;
          state.modelMissing = false;
          setCaptureDisabled(false);
        } catch (sessErr) {
          console.error("[Basira] Failed to create ONNX session:", sessErr);
          state.session = null;
          state.sessionError = sessErr && sessErr.message ? sessErr.message : String(sessErr);
          state.modelMissing = false;
          el("customModelRow").classList.remove("hidden");
        }
      } else {
        state.modelMissing = true;
        state.sessionError = null;
        el("customModelRow").classList.remove("hidden");
      }
    } catch (fetchErr) {
      console.error("[Basira] Failed to fetch ONNX model:", fetchErr);
      state.modelMissing = true;
      state.sessionError = fetchErr && fetchErr.message ? fetchErr.message : String(fetchErr);
      el("customModelRow").classList.remove("hidden");
    }

    applyLanguage(state.lang);
  }

  window.addEventListener("DOMContentLoaded", () => {
    initSplash();
    initRuntime();
  });
})();
