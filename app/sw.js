/* Basira AI Offline PWA — Service Worker */
const CACHE_NAME = "basira-pwa-v11";

const CORE_ASSETS = [
  "./",
  "./index.html",
  "./styles.css",
  "./manifest.webmanifest",
  "./js/i18n.js",
  "./js/preprocess.js",
  "./js/quality_gate.js",
  "./js/app.js",
  "./vendor/ort/ort.wasm.min.js",
  "./vendor/ort/ort-wasm-simd-threaded.mjs",
  "./vendor/ort/ort-wasm-simd-threaded.wasm",
  "./vendor/opencv/opencv.js",
  "./vendor/fonts/bitter-latin-600-normal.woff2",
  "./vendor/fonts/bitter-latin-700-normal.woff2",
  "./vendor/fonts/ibm-plex-sans-latin-400-normal.woff2",
  "./vendor/fonts/ibm-plex-sans-latin-600-normal.woff2",
  "./vendor/fonts/ibm-plex-sans-latin-700-normal.woff2",
  "./vendor/fonts/noto-nastaliq-urdu-arabic-400-normal.woff2",
  "./vendor/fonts/noto-nastaliq-urdu-arabic-700-normal.woff2",
  "./model/model_card.json",
  "./icons/eye-mark.svg",
  "./icons/favicon.svg",
  "./icons/icon-192.png",
  "./icons/icon-512.png",
  "./icons/icon-512-maskable.png"
];

async function cacheOneAsset(cache, url) {
  try {
    const resp = await fetch(url, { cache: "no-cache" });
    if (resp && resp.ok) {
      await cache.put(url, resp);
    }
  } catch (_err) {
    // Do not let a single asset failure abort Service Worker install
  }
}

self.addEventListener("install", (event) => {
  event.waitUntil(
    caches.open(CACHE_NAME).then(async (cache) => {
      const urlsToCache = new Set(CORE_ASSETS);
      try {
        const cardResp = await fetch("./model/model_card.json", { cache: "no-cache" });
        if (cardResp && cardResp.ok) {
          const card = await cardResp.clone().json();
          await cache.put("./model/model_card.json", cardResp);
          if (card?.model?.recommended_file) {
            urlsToCache.add(`./model/${card.model.recommended_file}`);
          }
          if (card?.model?.app_model_path) {
            urlsToCache.add(`./${card.model.app_model_path.replace(/^\.?\//, "")}`);
          }
        }
      } catch (_err) {
        // Fallback: still attempt default fp16 filename if model_card.json fetch failed
        urlsToCache.add("./model/b0_referable_augrobust_s42_fp16.onnx");
      }

      for (const url of urlsToCache) {
        await cacheOneAsset(cache, url);
      }
      await self.skipWaiting();
    })
  );
});

self.addEventListener("activate", (event) => {
  event.waitUntil(
    caches.keys().then((keys) =>
      Promise.all(
        keys
          .filter((k) => k !== CACHE_NAME)
          .map((k) => caches.delete(k))
      )
    ).then(() => self.clients.claim())
  );
});

self.addEventListener("fetch", (event) => {
  if (event.request.method !== "GET") return;
  const reqUrl = new URL(event.request.url);
  if (reqUrl.origin !== self.location.origin || reqUrl.pathname.endsWith(".apk")) return;

  // Network-first for model_card.json, falling back to cache offline
  if (reqUrl.pathname.endsWith("/model/model_card.json")) {
    event.respondWith(
      fetch(event.request)
        .then((networkResp) => {
          if (networkResp && networkResp.status === 200) {
            const copy = networkResp.clone();
            caches.open(CACHE_NAME).then((cache) => cache.put(event.request, copy));
          }
          return networkResp;
        })
        .catch(() => caches.match(event.request, { ignoreSearch: true }))
    );
    return;
  }

  // Cache-first for app shell, vendored runtimes, and ONNX weights
  event.respondWith(
    caches.match(event.request, { ignoreSearch: true }).then((cached) => {
      if (cached) {
        return cached;
      }
      return fetch(event.request).then((networkResp) => {
        if (networkResp && networkResp.status === 200 && networkResp.type === "basic") {
          const copy = networkResp.clone();
          caches.open(CACHE_NAME).then((cache) => cache.put(event.request, copy));
        }
        return networkResp;
      });
    })
  );
});
