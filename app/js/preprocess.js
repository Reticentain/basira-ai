/**
 * app/js/preprocess.js
 * ====================
 * Stage-1 and Stage-2 fundus preprocessing in JS using vendored OpenCV.js,
 * matching src/basira/data/preprocess.py (crop_black_borders, pad_to_square,
 * resize, apply_clahe_lab, background zeroing, and ImageNet normalization).
 *
 * Works in both Browser (<script>) and Node.js (require).
 */

(function (root, factory) {
  if (typeof module === "object" && module.exports) {
    module.exports = factory();
  } else {
    root.BasiraPreprocess = factory();
  }
})(typeof self !== "undefined" ? self : this, function () {
  "use strict";

  async function resolveOpenCV(cvOrPromise) {
    const resolved = await Promise.resolve(cvOrPromise);
    if (resolved && resolved.Mat) {
      return resolved;
    }
    return new Promise((resolve) => {
      if (resolved && typeof resolved === "object") {
        resolved.onRuntimeInitialized = () => resolve(resolved);
      }
    });
  }

  function makeFullMask(cv, h, w) {
    return new cv.Mat(h, w, cv.CV_8UC1, new cv.Scalar(255));
  }

  /**
   * Detect the circular fundus region and crop away black surrounding borders.
   * Mirrors Python `crop_black_borders(img, tol=10, min_area_ratio=0.02)`.
   */
  function cropBlackBorders(cv, rgbMat, tol = 10, minAreaRatio = 0.02) {
    const h = rgbMat.rows;
    const w = rgbMat.cols;

    const gray = new cv.Mat();
    const blurred = new cv.Mat();
    const rawMask = new cv.Mat();
    const cleaned = new cv.Mat();
    const labels = new cv.Mat();
    const stats = new cv.Mat();
    const centroids = new cv.Mat();

    const blurK = Math.max(5, Math.floor(Math.min(h, w) / 100) * 2 + 1);
    const openK = Math.max(15, Math.floor(Math.min(h, w) / 50) * 2 + 1);
    const kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, new cv.Size(openK, openK));

    try {
      cv.cvtColor(rgbMat, gray, cv.COLOR_RGB2GRAY);
      cv.GaussianBlur(gray, blurred, new cv.Size(blurK, blurK), 0);
      cv.threshold(blurred, rawMask, tol, 255, cv.THRESH_BINARY);
      cv.morphologyEx(rawMask, cleaned, cv.MORPH_OPEN, kernel);

      const numLabels = cv.connectedComponentsWithStats(cleaned, labels, stats, centroids, 8);
      if (numLabels < 2) {
        return { cropped: rgbMat.clone(), mask: makeFullMask(cv, h, w) };
      }

      let largestLabel = 1;
      let largestArea = -1;
      for (let lbl = 1; lbl < numLabels; lbl++) {
        const area = stats.intAt(lbl, cv.CC_STAT_AREA);
        if (area > largestArea) {
          largestArea = area;
          largestLabel = lbl;
        }
      }

      if (largestArea < minAreaRatio * (h * w)) {
        return { cropped: rgbMat.clone(), mask: makeFullMask(cv, h, w) };
      }

      const left = stats.intAt(largestLabel, cv.CC_STAT_LEFT);
      const top = stats.intAt(largestLabel, cv.CC_STAT_TOP);
      const cw = stats.intAt(largestLabel, cv.CC_STAT_WIDTH);
      const ch = stats.intAt(largestLabel, cv.CC_STAT_HEIGHT);

      if (ch < 10 || cw < 10) {
        return { cropped: rgbMat.clone(), mask: makeFullMask(cv, h, w) };
      }

      const componentMask = new cv.Mat(h, w, cv.CV_8UC1);
      const labelData = labels.data32S;
      const maskData = componentMask.data;
      const totalPx = h * w;
      for (let i = 0; i < totalPx; i++) {
        maskData[i] = labelData[i] === largestLabel ? 255 : 0;
      }

      const rect = new cv.Rect(left, top, cw, ch);
      const roiImg = rgbMat.roi(rect);
      const roiMask = componentMask.roi(rect);
      // OpenCV.js roi().clone() can preserve non-contiguous row stride; copyTo a fresh Mat guarantees contiguous .data
      const cropped = new cv.Mat(ch, cw, rgbMat.type());
      const retinaMask = new cv.Mat(ch, cw, componentMask.type());
      roiImg.copyTo(cropped);
      roiMask.copyTo(retinaMask);

      roiImg.delete();
      roiMask.delete();
      componentMask.delete();

      return { cropped, mask: retinaMask, cropBox: [left, top, cw, ch] };
    } finally {
      gray.delete();
      blurred.delete();
      rawMask.delete();
      cleaned.delete();
      labels.delete();
      stats.delete();
      centroids.delete();
      kernel.delete();
    }
  }

  /**
   * Pad shorter dimension symmetrically with padValue to yield a square Mat.
   */
  function padToSquare(cv, mat, padValue = 0) {
    const h = mat.rows;
    const w = mat.cols;
    if (h === w) {
      return mat.clone();
    }
    let top = 0, bottom = 0, left = 0, right = 0;
    if (h > w) {
      const diff = h - w;
      left = Math.floor(diff / 2);
      right = diff - left;
    } else {
      const diff = w - h;
      top = Math.floor(diff / 2);
      bottom = diff - top;
    }
    const dst = new cv.Mat();
    const borderVal = new cv.Scalar(padValue, padValue, padValue, padValue);
    cv.copyMakeBorder(mat, dst, top, bottom, left, right, cv.BORDER_CONSTANT, borderVal);
    return dst;
  }

  /**
   * Apply CLAHE in LAB color space strictly on the L (luminance) channel.
   */
  function applyClaheLab(cv, rgbMat, clipLimit = 2.0, tileGrid = [8, 8]) {
    const lab = new cv.Mat();
    const channels = new cv.MatVector();
    const cl = new cv.Mat();
    const enhancedLab = new cv.Mat();
    const mergedVec = new cv.MatVector();
    const outRgb = new cv.Mat();
    const clahe = new cv.CLAHE(clipLimit, new cv.Size(tileGrid[0], tileGrid[1]));

    try {
      cv.cvtColor(rgbMat, lab, cv.COLOR_RGB2Lab);
      cv.split(lab, channels);
      const lCh = channels.get(0);
      const aCh = channels.get(1);
      const bCh = channels.get(2);

      clahe.apply(lCh, cl);
      mergedVec.push_back(cl);
      mergedVec.push_back(aCh);
      mergedVec.push_back(bCh);
      cv.merge(mergedVec, enhancedLab);
      cv.cvtColor(enhancedLab, outRgb, cv.COLOR_Lab2RGB);

      lCh.delete();
      aCh.delete();
      bCh.delete();
      return outRgb;
    } finally {
      lab.delete();
      channels.delete();
      cl.delete();
      enhancedLab.delete();
      mergedVec.delete();
      clahe.delete();
    }
  }

  /**
   * Stage 1: crop_and_enhance from raw RGB/RGBA Uint8Array.
   * Returns Uint8Array of shape (targetSize, targetSize, 3) RGB.
   */
  function cropAndEnhance(cv, pixelData, width, height, channels = 3, options = {}) {
    const targetSize = options.size ?? 256;
    const applyClahe = options.applyClahe ?? true;
    const claheClipLimit = options.claheClipLimit ?? 2.0;
    const claheTileGrid = options.claheTileGrid ?? [8, 8];
    const tol = options.tol ?? 10;

    let srcMat;
    if (channels === 4) {
      const rgbaMat = cv.matFromArray(height, width, cv.CV_8UC4, pixelData);
      srcMat = new cv.Mat();
      cv.cvtColor(rgbaMat, srcMat, cv.COLOR_RGBA2RGB);
      rgbaMat.delete();
    } else if (channels === 3) {
      srcMat = cv.matFromArray(height, width, cv.CV_8UC3, pixelData);
    } else {
      throw new Error(`Expected 3 (RGB) or 4 (RGBA) channels, got ${channels}`);
    }

    let cropped = null, mask = null;
    let squared = null, squaredMask = null;
    const resized = new cv.Mat();
    const resizedMask = new cv.Mat();
    let enhanced = null;

    try {
      ({ cropped, mask } = cropBlackBorders(cv, srcMat, tol));
      squared = padToSquare(cv, cropped, 0);
      squaredMask = padToSquare(cv, mask, 0);

      const interp = squared.rows >= targetSize ? cv.INTER_AREA : cv.INTER_LINEAR;
      cv.resize(squared, resized, new cv.Size(targetSize, targetSize), 0, 0, interp);
      cv.resize(squaredMask, resizedMask, new cv.Size(targetSize, targetSize), 0, 0, cv.INTER_NEAREST);

      if (applyClahe) {
        enhanced = applyClaheLab(cv, resized, claheClipLimit, claheTileGrid);
      } else {
        enhanced = resized.clone();
      }

      const outData = new Uint8Array(enhanced.data);
      const maskData = resizedMask.data;
      const totalPx = targetSize * targetSize;
      for (let i = 0; i < totalPx; i++) {
        if (maskData[i] === 0) {
          const base = i * 3;
          outData[base] = 0;
          outData[base + 1] = 0;
          outData[base + 2] = 0;
        }
      }
      return outData;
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

  /**
   * Stage 2: Convert RGB uint8 [0, 255] to Float32Array NCHW (1, 3, H, W)
   * normalized with ImageNet mean/std.
   */
  function toTensorAndNormalize(
    rgbUint8,
    size = 256,
    mean = [0.485, 0.456, 0.406],
    std = [0.229, 0.224, 0.225]
  ) {
    const totalPx = size * size;
    const tensor = new Float32Array(3 * totalPx);
    const inv255 = 1.0 / 255.0;
    const m0 = mean[0], m1 = mean[1], m2 = mean[2];
    const s0 = std[0], s1 = std[1], s2 = std[2];

    for (let i = 0; i < totalPx; i++) {
      const base = i * 3;
      tensor[i] = (rgbUint8[base] * inv255 - m0) / s0;
      tensor[totalPx + i] = (rgbUint8[base + 1] * inv255 - m1) / s1;
      tensor[2 * totalPx + i] = (rgbUint8[base + 2] * inv255 - m2) / s2;
    }
    return tensor;
  }

  return {
    resolveOpenCV,
    cropBlackBorders,
    padToSquare,
    applyClaheLab,
    cropAndEnhance,
    toTensorAndNormalize,
  };
});
