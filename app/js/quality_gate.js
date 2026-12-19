/**
 * app/js/quality_gate.js
 * ======================
 * On-device image quality metrics & Quality Gate (5% tier) matching
 * src/basira/eval/quality.py:
 *   - binary_fill_holes on retina mask
 *   - sharpness (variance of Laplacian on green channel inside eroded retina)
 *   - noise_sigma (MAD of Immerkaer 3x3 high-pass operator on green channel)
 *   - mean_brightness, contrast (luminance std), retina_fill_fraction
 *   - composite score Q & 5% tier threshold check from model_card.json
 */

(function (root, factory) {
  if (typeof module === "object" && module.exports) {
    module.exports = factory();
  } else {
    root.BasiraQualityGate = factory();
  }
})(typeof self !== "undefined" ? self : this, function () {
  "use strict";

  const IMMERKAER_KERNEL = [1.0, -2.0, 1.0, -2.0, 4.0, -2.0, 1.0, -2.0, 1.0];

  /**
   * Fill interior 0-holes surrounded by 1-pixels (matches scipy.ndimage.binary_fill_holes).
   */
  function binaryFillHoles(mask, h, w) {
    const n = h * w;
    const visited = new Uint8Array(n);
    const queue = new Int32Array(n);
    let head = 0;
    let tail = 0;

    function pushIfExterior(idx) {
      if (mask[idx] === 0 && visited[idx] === 0) {
        visited[idx] = 1;
        queue[tail++] = idx;
      }
    }

    for (let x = 0; x < w; x++) {
      pushIfExterior(x);
      pushIfExterior((h - 1) * w + x);
    }
    for (let y = 0; y < h; y++) {
      pushIfExterior(y * w);
      pushIfExterior(y * w + (w - 1));
    }

    while (head < tail) {
      const cur = queue[head++];
      const y = Math.floor(cur / w);
      const x = cur - y * w;
      if (x > 0) pushIfExterior(cur - 1);
      if (x + 1 < w) pushIfExterior(cur + 1);
      if (y > 0) pushIfExterior(cur - w);
      if (y + 1 < h) pushIfExterior(cur + w);
    }

    const filled = new Uint8Array(n);
    for (let i = 0; i < n; i++) {
      filled[i] = visited[i] === 0 ? 1 : 0;
    }
    return filled;
  }

  function medianFloat64(arr) {
    if (arr.length === 0) return 0.0;
    const sorted = Float64Array.from(arr).sort();
    const mid = Math.floor(sorted.length / 2);
    if (sorted.length % 2 === 1) {
      return sorted[mid];
    }
    return 0.5 * (sorted[mid - 1] + sorted[mid]);
  }

  /**
   * Compute image quality metrics matching Python `compute_image_quality_metrics`.
   */
  function computeImageQualityMetrics(cv, rgbUint8, size = 256, fillHoles = true) {
    const totalPixels = size * size;
    let rawMask = new Uint8Array(totalPixels);
    let anyFg = false;

    for (let i = 0; i < totalPixels; i++) {
      const b = i * 3;
      if (rgbUint8[b] > 0 || rgbUint8[b + 1] > 0 || rgbUint8[b + 2] > 0) {
        rawMask[i] = 1;
        anyFg = true;
      }
    }

    const retinaMask = fillHoles && anyFg ? binaryFillHoles(rawMask, size, size) : rawMask;
    let retinaPixelCount = 0;
    for (let i = 0; i < totalPixels; i++) {
      if (retinaMask[i]) retinaPixelCount++;
    }

    const fillFraction = totalPixels > 0 ? retinaPixelCount / totalPixels : 0.0;
    if (retinaPixelCount === 0) {
      return {
        sharpness: 0.0,
        noise_sigma: 0.0,
        mean_brightness: 0.0,
        contrast: 0.0,
        retina_fill_fraction: 0.0,
        corner_black_fraction: 1.0,
        mean_r: 0.0,
        mean_g: 0.0,
        mean_b: 0.0,
        rg_ratio: 1.0,
        rb_ratio: 1.0,
      };
    }

    let rgbSum = 0.0;
    let rSum = 0.0;
    let gSum = 0.0;
    let bSum = 0.0;
    const luminances = new Float64Array(retinaPixelCount);
    const gData = new Float64Array(totalPixels);
    let pIdx = 0;
    let lumSum = 0.0;

    for (let i = 0; i < totalPixels; i++) {
      const b = i * 3;
      const r = rgbUint8[b];
      const g = rgbUint8[b + 1];
      const bl = rgbUint8[b + 2];
      gData[i] = g;
      if (retinaMask[i]) {
        rgbSum += r + g + bl;
        rSum += r;
        gSum += g;
        bSum += bl;
        const lum = 0.299 * r + 0.587 * g + 0.114 * bl;
        luminances[pIdx++] = lum;
        lumSum += lum;
      }
    }

    const meanBrightness = rgbSum / (retinaPixelCount * 3.0);
    const meanLum = lumSum / retinaPixelCount;
    let lumVarSum = 0.0;
    for (let i = 0; i < retinaPixelCount; i++) {
      const d = luminances[i] - meanLum;
      lumVarSum += d * d;
    }
    const contrast = Math.sqrt(lumVarSum / retinaPixelCount);

    // Erode retina mask with 5x5 ellipse for interior sharpness & noise
    const maskMat = cv.matFromArray(size, size, cv.CV_8UC1, retinaMask);
    const innerMat = new cv.Mat();
    const erodeK = cv.getStructuringElement(cv.MORPH_ELLIPSE, new cv.Size(5, 5));
    const gMat = cv.matFromArray(size, size, cv.CV_64F, gData);
    const lapMat = new cv.Mat();
    const respMat = new cv.Mat();
    const immerKernel = cv.matFromArray(3, 3, cv.CV_64F, IMMERKAER_KERNEL);

    try {
      cv.erode(maskMat, innerMat, erodeK);
      const innerData = innerMat.data;
      let innerCount = 0;
      for (let i = 0; i < totalPixels; i++) {
        if (innerData[i] > 0) innerCount++;
      }
      const evalMask = innerCount > 50 ? innerData : retinaMask;
      const evalCount = innerCount > 50 ? innerCount : retinaPixelCount;

      cv.Laplacian(gMat, lapMat, cv.CV_64F, 3);
      cv.filter2D(gMat, respMat, cv.CV_64F, immerKernel);

      const lapArr = lapMat.data64F;
      const respArr = respMat.data64F;

      let lapSum = 0.0;
      const evalLap = new Float64Array(evalCount);
      const evalResp = new Float64Array(evalCount);
      let eIdx = 0;
      for (let i = 0; i < totalPixels; i++) {
        if (evalMask[i] > 0) {
          const lv = lapArr[i];
          evalLap[eIdx] = lv;
          evalResp[eIdx] = respArr[i];
          lapSum += lv;
          eIdx++;
        }
      }

      const lapMean = lapSum / evalCount;
      let lapVarSum = 0.0;
      for (let i = 0; i < evalCount; i++) {
        const d = evalLap[i] - lapMean;
        lapVarSum += d * d;
      }
      const sharpness = lapVarSum / evalCount;

      const med = medianFloat64(evalResp);
      const absDev = new Float64Array(evalCount);
      for (let i = 0; i < evalCount; i++) {
        absDev[i] = Math.abs(evalResp[i] - med);
      }
      const mad = medianFloat64(absDev);
      const noiseSigma = (mad / 0.67448975) / 6.0;

      const meanR = rSum / retinaPixelCount;
      const meanG = gSum / retinaPixelCount;
      const meanB = bSum / retinaPixelCount;
      const rgRatio = meanR / (meanG + 1e-6);
      const rbRatio = meanR / (meanB + 1e-6);

      const ck = Math.max(4, Math.floor(size / 16));
      let cornerBlackCount = 0;
      const cornerTotal = 4 * ck * ck;
      for (let cy = 0; cy < ck; cy++) {
        for (let cx = 0; cx < ck; cx++) {
          const coords = [
            cy * size + cx,
            cy * size + (size - ck + cx),
            (size - ck + cy) * size + cx,
            (size - ck + cy) * size + (size - ck + cx),
          ];
          for (let k = 0; k < 4; k++) {
            const p = coords[k] * 3;
            if (rgbUint8[p] === 0 && rgbUint8[p + 1] === 0 && rgbUint8[p + 2] === 0) {
              cornerBlackCount++;
            }
          }
        }
      }
      const cornerBlackFraction = cornerTotal > 0 ? cornerBlackCount / cornerTotal : 1.0;

      return {
        sharpness,
        noise_sigma: noiseSigma,
        mean_brightness: meanBrightness,
        contrast,
        retina_fill_fraction: fillFraction,
        corner_black_fraction: cornerBlackFraction,
        mean_r: meanR,
        mean_g: meanG,
        mean_b: meanB,
        rg_ratio: rgRatio,
        rb_ratio: rbRatio,
      };
    } finally {
      maskMat.delete();
      innerMat.delete();
      erodeK.delete();
      gMat.delete();
      lapMat.delete();
      respMat.delete();
      immerKernel.delete();
    }
  }

  /**
   * Evaluate the 5% Quality Gate tier from model_card.json.
   */
  function evaluateQualityGate(metrics, qualityGateCfg) {
    if (!qualityGateCfg || !qualityGateCfg.stats || qualityGateCfg.composite_score_threshold == null) {
      return {
        available: false,
        rejected: false,
        qualityScore: null,
        reasons: [],
        metrics,
      };
    }

    const st = qualityGateCfg.stats;
    const zSharp = (Math.log1p(metrics.sharpness) - st.sharp_mean) / (st.sharp_std + 1e-6);
    const zContrast = (metrics.contrast - st.contrast_mean) / (st.contrast_std + 1e-6);
    const zFill = (metrics.retina_fill_fraction - st.fill_mean) / (st.fill_std + 1e-6);
    const zBright = -Math.abs(metrics.mean_brightness - st.bright_median) / (st.bright_std + 1e-6);

    const qualityScore = zSharp + 1.2 * zContrast + 0.8 * zFill + 1.0 * zBright;

    const lowQuality = qualityScore < qualityGateCfg.composite_score_threshold;
    const highNoise =
      qualityGateCfg.noise_sigma_threshold != null &&
      metrics.noise_sigma > qualityGateCfg.noise_sigma_threshold;

    const reasons = [];
    if (highNoise) reasons.push("noise");
    if (lowQuality) {
      if (zSharp < -1.0) reasons.push("blur");
      if (zBright < -1.0) reasons.push("brightness");
      if (zContrast < -1.0) reasons.push("contrast");
      if (zFill < -1.0) reasons.push("framing");
      if (reasons.length === 0) reasons.push("composite");
    }

    return {
      available: true,
      rejected: Boolean(lowQuality || highNoise),
      qualityScore,
      reasons,
      metrics,
    };
  }

  /**
   * Evaluate separate non-retinal image check (RetinalImageCheck from model_card.json).
   */
  function evaluateRetinalCheck(metrics, retinalCheckCfg) {
    if (!retinalCheckCfg || !retinalCheckCfg.is_fitted || !retinalCheckCfg.bounds) {
      return {
        available: false,
        rejected: false,
        message: "Not a retinal image",
        reasons: [],
      };
    }

    const b = retinalCheckCfg.bounds;
    const reasons = [];
    const fill = Number(metrics.retina_fill_fraction ?? 0.0);
    const bright = Number(metrics.mean_brightness ?? 0.0);
    const rg = Number(metrics.rg_ratio ?? 1.0);
    const rb = Number(metrics.rb_ratio ?? 1.0);
    const cornerBlk = Number(metrics.corner_black_fraction ?? 1.0);

    if (fill < b.fill_min || fill > b.fill_max) reasons.push("retina_fill_fraction");
    if (bright < b.min_brightness) reasons.push("mean_brightness");
    if (rg < b.rg_min || rg > b.rg_max) reasons.push("rg_ratio");
    if (rb < b.rb_min || rb > b.rb_max) reasons.push("rb_ratio");
    if (cornerBlk < b.min_corner_black) reasons.push("corner_black_fraction");

    return {
      available: true,
      rejected: reasons.length > 0,
      message: retinalCheckCfg.message || "Not a retinal image",
      reasons,
    };
  }

  function poolLastFeatures(lastFeatures, featureShape) {
    let channels = 0;
    let spatial = 1;
    if (Array.isArray(featureShape) && featureShape.length === 4) {
      channels = Number(featureShape[1]);
      spatial = Number(featureShape[2]) * Number(featureShape[3]);
    } else if (Array.isArray(featureShape) && featureShape.length === 3) {
      channels = Number(featureShape[0]);
      spatial = Number(featureShape[1]) * Number(featureShape[2]);
    } else {
      channels = lastFeatures.length;
      spatial = 1;
    }

    const pooled = new Float64Array(channels);
    const invSpatial = spatial > 0 ? 1.0 / spatial : 1.0;
    for (let c = 0; c < channels; c++) {
      let s = 0.0;
      const offset = c * spatial;
      for (let hw = 0; hw < spatial; hw++) {
        s += Number(lastFeatures[offset + hw]);
      }
      pooled[c] = s * invSpatial;
    }
    return pooled;
  }

  /**
   * Stage-2 Feature-based OOD check on global-average-pooled `last_features`.
   * Computes Mahalanobis distance in the PCA subspace fitted on eyepacs_val.
   */
  function evaluateFeatureOOD(lastFeatures, featureShape, featureOodCfg) {
    if (
      !featureOodCfg ||
      !featureOodCfg.is_fitted ||
      !lastFeatures ||
      !featureOodCfg.mean ||
      !featureOodCfg.pca_components ||
      !featureOodCfg.eigenvalues
    ) {
      return {
        available: false,
        rejected: false,
        distance: null,
        threshold: null,
        message: "Not a retinal image",
        reasons: [],
      };
    }

    const pooled = poolLastFeatures(lastFeatures, featureShape);
    const channels = pooled.length;

    const mean = featureOodCfg.mean;
    const comps = featureOodCfg.pca_components;
    const eig = featureOodCfg.eigenvalues;
    const regEps = Number(featureOodCfg.reg_eps ?? 1e-4);
    const threshold = Number(featureOodCfg.threshold);

    let d2 = 0.0;
    for (let k = 0; k < comps.length; k++) {
      const compK = comps[k];
      let proj = 0.0;
      for (let c = 0; c < channels; c++) {
        proj += (pooled[c] - Number(mean[c])) * Number(compK[c]);
      }
      d2 += (proj * proj) / (Number(eig[k]) + regEps);
    }
    const distance = Math.sqrt(Math.max(0.0, d2));
    const rejected = distance > threshold;

    return {
      available: true,
      rejected,
      distance,
      threshold,
      message: featureOodCfg.message || "Not a retinal image",
      reasons: rejected ? ["feature_ood"] : [],
    };
  }

  /**
   * Supervised "is-fundus" linear probe (dot product + bias + sigmoid) on pooled `last_features`.
   */
  function evaluateFeatureProbe(lastFeatures, featureShape, featureProbeCfg) {
    if (
      !featureProbeCfg ||
      !featureProbeCfg.is_fitted ||
      !lastFeatures ||
      !Array.isArray(featureProbeCfg.weights)
    ) {
      return {
        available: false,
        rejected: false,
        prob: null,
        threshold: null,
        message: "Not a retinal image",
        reasons: [],
      };
    }

    const pooled = poolLastFeatures(lastFeatures, featureShape);
    const weights = featureProbeCfg.weights;
    const bias = Number(featureProbeCfg.bias ?? 0.0);
    const threshold = Number(featureProbeCfg.threshold ?? 0.5);
    const n = Math.min(pooled.length, weights.length);

    let z = bias;
    for (let c = 0; c < n; c++) {
      z += pooled[c] * Number(weights[c]);
    }
    const zClamped = Math.max(-60.0, Math.min(60.0, z));
    const prob = 1.0 / (1.0 + Math.exp(-zClamped));
    const rejected = prob < threshold;

    return {
      available: true,
      rejected,
      prob,
      threshold,
      message: featureProbeCfg.message || "Not a retinal image",
      reasons: rejected ? ["feature_probe"] : [],
    };
  }

  return {
    binaryFillHoles,
    computeImageQualityMetrics,
    evaluateQualityGate,
    evaluateRetinalCheck,
    evaluateFeatureOOD,
    evaluateFeatureProbe,
  };
});
