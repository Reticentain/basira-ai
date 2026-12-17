/**
 * app/js/i18n.js
 * ==============
 * English and Urdu (RTL) UI translations for the Basira AI offline PWA.
 */

(function (root, factory) {
  if (typeof module === "object" && module.exports) {
    module.exports = factory();
  } else {
    root.BasiraI18n = factory();
  }
})(typeof self !== "undefined" ? self : this, function () {
  "use strict";

  const STRINGS = {
    en: {
      dir: "ltr",
      lang: "en",
      appTitle: "Basira AI",
      appSubtitle: "On-Device Diabetic Retinopathy Screening",
      toggleLabel: "اردو",
      statusLoading: "Loading offline AI runtime...",
      statusReady: "Ready (Offline WASM)",
      statusNoModel: "Model file missing — copy model.onnx into app/model/ or load below.",
      statusSessionError: "Model failed to initialize",
      captureButton: "Take Photo / Choose Image",
      loadCustomModel: "Load local .onnx file (optional)",
      analyzing: "Checking image quality & running inference...",
      retakeTitle: "Please retake the photo",
      retakeBody:
        "Image quality did not pass the 5% quality gate. No screening result can be shown.",
      notRetinalTitle: "Not a retinal image",
      notRetinalBody:
        "This image does not appear to be a retinal fundus photograph. No screening result can be shown.",
      resultRefer: "Refer",
      resultNoRefer: "No referral",
      riskLabel: "Referable DR Risk",
      thresholdLabel: "Operating threshold",
      qualityOk: "Quality check passed",
      qualityWarnTitle: "Quality details",
      sharpness: "Sharpness",
      brightness: "Brightness",
      noise: "Noise sigma",
      reasonNoise: "Excessive sensor noise / grain",
      reasonBlur: "Out of focus / low sharpness",
      reasonBrightness: "Over- or under-exposed illumination",
      reasonContrast: "Low retinal contrast",
      reasonFraming: "Incomplete retina framing",
      reasonComposite: "Overall image quality below threshold",
      reasonFill: "Retina disc fill out of expected range",
      reasonColorRg: "Red/green color balance does not match fundus",
      reasonColorRb: "Red/blue color balance does not match fundus",
      reasonCornerBlack: "Corners are not masked/dark like a fundus disc",
      reasonDark: "Image is too dark / blank",
      reasonFeatureOod: "Image features do not match a retinal fundus photograph",
      latencySummary: "Timing details",
      latencyTotal: "Total",
      latencyPreprocess: "Preprocessing",
      latencyQualityGate: "Quality gate",
      latencyInference: "Inference",
      camToggle: "Show feature activation map (CAM)",
      disclaimerTitle: "Important Notice",
      disclaimerText:
        "Screening aid only — not a medical device and not a medical diagnosis. Always consult a qualified eye-care clinician.",
      offlineBadge: "Offline-capable PWA",
      splashSkip: "Tap anywhere to skip",
      errorTitle: "Unable to process image",
      errorProcessing: "Processing failed",
      errorNotReady: "Offline AI model is still loading. Please wait a moment and try again.",
    },
    ur: {
      dir: "rtl",
      lang: "ur",
      appTitle: "بصیرہ اے آئی",
      appSubtitle: "ذیابیطس ریٹینوپیتھی کی آف لائن اسکریننگ",
      toggleLabel: "English",
      statusLoading: "آف لائن ماڈل لوڈ ہو رہا ہے...",
      statusReady: "تیار ہے (آف لائن)",
      statusNoModel: "ماڈل فائل موجود نہیں — app/model/model.onnx شامل کریں۔",
      statusSessionError: "ماڈل لوڈ کرنے میں خرابی",
      captureButton: "تصویر کھینچیں یا منتخب کریں",
      loadCustomModel: "مقامی .onnx فائل منتخب کریں (اختیاری)",
      analyzing: "تصویر کے معیار اور اسکریننگ کا تجزیہ جاری ہے...",
      retakeTitle: "براہِ کرم تصویر دوبارہ لیں",
      retakeBody:
        "تصویر کا معیار مطلوبہ معیار (5% گیٹ) پر پورا نہیں اترا، اس لیے نتیجہ نہیں دکھایا جا سکتا۔",
      notRetinalTitle: "یہ ریٹینا کی تصویر نہیں ہے",
      notRetinalBody:
        "یہ تصویر ریٹینا فنڈس فوٹو معلوم نہیں ہوتی، اس لیے اسکریننگ کا نتیجہ نہیں دکھایا جا سکتا۔",
      resultRefer: "ریفر کریں",
      resultNoRefer: "ریفرل کی ضرورت نہیں",
      riskLabel: "ریفر ایبل خطرہ",
      thresholdLabel: "حدِ فیصلہ",
      qualityOk: "تصویر کا معیار درست ہے",
      qualityWarnTitle: "معیار کی تفصیل",
      sharpness: "شفافیت",
      brightness: "روشنی",
      noise: "شور (Noise)",
      reasonNoise: "تصویر میں زیادہ شور / دھندلاہٹ",
      reasonBlur: "فوکس درست نہیں / تصویر دھندلی ہے",
      reasonBrightness: "روشنی بہت کم یا بہت زیادہ ہے",
      reasonContrast: "ریٹینا کا کنٹراسٹ کم ہے",
      reasonFraming: "ریٹینا مکمل طور پر فریم میں نہیں",
      reasonComposite: "مجموعی معیار مقررہ حد سے کم ہے",
      reasonFill: "ریٹینا ڈسک کا رقبہ متوقع حد سے باہر ہے",
      reasonColorRg: "سرخ/سبز رنگ کا توازن فنڈس کے مطابق نہیں",
      reasonColorRb: "سرخ/نیلا رنگ کا توازن فنڈس کے مطابق نہیں",
      reasonCornerBlack: "کونے فنڈس تصویر کی طرح سیاہ نہیں ہیں",
      reasonDark: "تصویر بہت تاریک یا خالی ہے",
      reasonFeatureOod: "تصویر کی خصوصیات ریٹینا فنڈس سے مطابقت نہیں رکھتیں",
      latencySummary: "وقت کی تفصیل",
      latencyTotal: "کل وقت",
      latencyPreprocess: "پری پروسیسنگ",
      latencyQualityGate: "کوالٹی گیٹ",
      latencyInference: "ماڈل انفرنس",
      camToggle: "فیچر ایکٹیویشن نقشہ (CAM) دکھائیں",
      disclaimerTitle: "اہم انتباہ",
      disclaimerText:
        "یہ صرف اسکریننگ میں مدد کے لیے ہے — یہ کوئی طبی آلہ یا حتمی تشخیص نہیں ہے۔ ہمیشہ مستند ڈاکٹر سے مشورہ کریں۔",
      offlineBadge: "آف لائن دستیاب",
      splashSkip: "جاری رکھنے کے لیے کہیں بھی ٹیپ کریں",
      errorTitle: "تصویر پر عمل نہیں ہو سکا",
      errorProcessing: "پروسیسنگ میں خرابی",
      errorNotReady: "آف لائن اے آئی ماڈل ابھی لوڈ ہو رہا ہے۔ براہِ کرم تھوڑا انتظار کریں اور دوبارہ کوشش کریں۔",
    },
  };

  return { STRINGS };
});
