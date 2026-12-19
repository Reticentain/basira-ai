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
      retinalWarnTitle: "Non-retinal image warning",
      retinalWarnBody:
        "This doesn't look like a retinal fundus photograph, so the result may be meaningless",
      showAnywayBtn: "Show result anyway",
      unverifiedBadge: "Unverified input",
      uploadFundusNote:
        "Use only retinal fundus photographs. Photos of objects, people or screens give meaningless results.",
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
      reasonFeatureProbe: "Supervised retinal feature check failed",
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
      howItWorksLink: "How it works",
      instTitle: "How Basira AI works",
      instWhatTitle: "What Basira AI is",
      instWhatBody:
        "An offline screening aid for diabetic retinopathy. It is decision support — not a medical diagnosis and not a medical device. Everything runs on this device; photos are never uploaded.",
      instPhotoTitle: "How to take a good photo",
      instPhotoBody:
        "Use retinal (fundus) photos only. Keep the retina centred and in focus with even lighting and no glare, showing the whole round retina. Retake the photo if the app asks.",
      instStepsTitle: "What happens next",
      instStep1: "Image quality check — may ask for a retake or flag non-retinal photos.",
      instStep2: "The model estimates a referable risk score on this device.",
      instStep3: 'The result is shown as "Refer" or "No referral".',
      instResultTitle: "How the result works",
      instResultTemplate:
        'Basira AI does not give a 0–4 severity grade. It estimates the probability of referable diabetic retinopathy (moderate or worse) and compares it with a fixed threshold ({threshold}) chosen so that about {spec}% of healthy eyes are correctly cleared. "Refer" means see an eye specialist; "No referral" does not mean the eyes are healthy — people with diabetes still need regular screening.',
      instLimitsTitle: "Limits",
      instLimitsBody:
        "Not validated on photos taken with phone cameras. Accuracy is lower on poor-quality images. The optional heat map is a coarse hint and not a lesion locator.",
      instContinue: "Continue",
      installLink: "Install on your phone",
      installTitle: "Install on your phone",
      installOfflineNote: "First load needs internet; after that, the app works completely offline.",
      installButton: "Install",
      installApkTitle: "Android app (APK)",
      installApkButton: "Download Android app (APK)",
      installApkNote: "About 30–40 MB. Works completely offline after install.",
      installApkSteps: [
        "Download the APK file.",
        'If Android warns, tap "Install anyway" and allow "Install unknown apps" for your browser once.',
        "Tap Install, then open Basira AI.",
      ],
      installAndroidTitle: "Android (Chrome)",
      installAndroidSteps: [
        "Open this page in Chrome.",
        "Tap the menu icon (⋮) in the top right.",
        'Tap "Install app" (or "Add to Home screen").',
      ],
      installIphoneTitle: "iPhone (Safari)",
      installIphoneSteps: [
        "Open this page in Safari.",
        "Tap the Share button at the bottom.",
        'Tap "Add to Home Screen".',
      ],
      installClose: "Back",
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
      retinalWarnTitle: "ریٹینا تصویر نہ ہونے کی تنبیہ",
      retinalWarnBody:
        "یہ آنکھ کے پردے (ریٹینا/فنڈس) کی تصویر معلوم نہیں ہوتی، اس لیے نتیجہ بے معنی ہو سکتا ہے",
      showAnywayBtn: "پھر بھی نتیجہ دکھائیں",
      unverifiedBadge: "غیر تصدیق شدہ تصویر",
      uploadFundusNote:
        "صرف آنکھ کے پردے (ریٹینا/فنڈس) کی تصاویر استعمال کریں۔ چیزوں، لوگوں یا اسکرین کی تصاویر کے نتائج بے معنی ہوتے ہیں۔",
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
      reasonFeatureProbe: "ریٹینا کی خصوصیات کی جانچ ناکام رہی",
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
      howItWorksLink: "یہ کیسے کام کرتا ہے",
      instTitle: "بصیرہ اے آئی کیسے کام کرتا ہے",
      instWhatTitle: "بصیرہ اے آئی کیا ہے",
      instWhatBody:
        "یہ ذیابیطس کی وجہ سے آنکھ کے پردے (ریٹینا) کی بیماری کی آف لائن اسکریننگ میں مددگار ٹول ہے۔ یہ صرف فیصلے میں معاونت ہے — حتمی طبی تشخیص یا طبی آلہ نہیں ہے۔ سب کچھ اسی ڈیوائس پر چلتا ہے؛ تصاویر کبھی اپ لوڈ نہیں ہوتیں۔",
      instPhotoTitle: "اچھی تصویر کیسے لیں",
      instPhotoBody:
        "صرف ریٹینا (فنڈس) کی تصویر استعمال کریں۔ پورا گول ریٹینا واضح، مرکز میں، اور یکساں روشنی میں بغیر چمک کے نظر آنا چاہیے۔ اگر ایپ کہے تو تصویر دوبارہ لیں۔",
      instStepsTitle: "آگے کیا ہوتا ہے",
      instStep1: "تصویر کے معیار کی جانچ — کم معیار یا غیر ریٹینا تصویر پر دوبارہ لینے کا کہا جا سکتا ہے۔",
      instStep2: "ماڈل اسی ڈیوائس پر خطرے کا اسکور نکالتا ہے۔",
      instStep3: 'نتیجہ "ریفر کریں" یا "ریفرل کی ضرورت نہیں" کی صورت میں دکھایا جاتا ہے۔',
      instResultTitle: "نتیجہ کیسے طے ہوتا ہے",
      instResultTemplate:
        'یہ ایپ 0 سے 4 تک بیماری کا درجہ نہیں دیتی۔ یہ درمیانی یا اس سے زیادہ درجے کی ریٹینوپیتھی کے امکان کا اندازہ لگاتی ہے اور اسے ایک مقررہ حد ({threshold}) سے پرکھتی ہے جو اس طرح چنی گئی ہے کہ تقریباً {spec}% صحت مند آنکھیں درست طور پر کلیئر ہوں۔ "ریفر کریں" کا مطلب ہے آنکھوں کے ماہر ڈاکٹر سے ملیں؛ "ریفرل کی ضرورت نہیں" کا مطلب یہ نہیں کہ آنکھیں مکمل صحت مند ہیں — ذیابیطس کے مریضوں کو باقاعدہ معائنہ کرانا ضروری ہے۔',
      instLimitsTitle: "حدود",
      instLimitsBody:
        "فون کیمرے سے لی گئی تصاویر پر اس کی توثیق نہیں ہوئی۔ خراب معیار کی تصاویر پر درستگی کم ہو جاتی ہے۔ اختیاری ہیٹ میپ صرف ایک عمومی اشارہ ہے، زخم کی درست جگہ بتانے والا آلہ نہیں۔",
      instContinue: "جاری رکھیں",
      installLink: "فون پر انسٹال کریں",
      installTitle: "فون پر انسٹال کریں",
      installOfflineNote: "پہلی بار لوڈ کرنے کے لیے انٹرنیٹ درکار ہے؛ اس کے بعد ایپ مکمل طور پر آف لائن کام کرتی ہے۔",
      installButton: "انسٹال کریں",
      installApkTitle: "اینڈرائیڈ ایپ (APK)",
      installApkButton: "اینڈرائیڈ ایپ (APK) ڈاؤن لوڈ کریں",
      installApkNote: "تقریباً 30–40 MB فائل۔ انسٹال ہونے کے بعد مکمل طور پر آف لائن کام کرتی ہے۔",
      installApkSteps: [
        "APK فائل ڈاؤن لوڈ کریں۔",
        'اگر اینڈرائیڈ وارننگ دے تو "Install anyway" پر ٹیپ کریں اور ایک بار اپنے براؤزر کو "Install unknown apps" کی اجازت دیں۔',
        "انسٹال پر ٹیپ کریں اور پھر بصیرہ اے آئی کھولیں۔",
      ],
      installAndroidTitle: "اینڈرائیڈ (Chrome)",
      installAndroidSteps: [
        "یہ صفحہ Chrome میں کھولیں۔",
        "اوپر دائیں کونے میں مینو (⋮) پر ٹیپ کریں۔",
        '"Install app" (یا "Add to Home screen") پر ٹیپ کریں۔',
      ],
      installIphoneTitle: "آئی فون (Safari)",
      installIphoneSteps: [
        "یہ صفحہ Safari میں کھولیں۔",
        "نیچے Share بٹن پر ٹیپ کریں۔",
        '"Add to Home Screen" پر ٹیپ کریں۔',
      ],
      installClose: "واپس",
    },
  };

  return { STRINGS };
});
