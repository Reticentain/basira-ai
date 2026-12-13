/* Basira AI Offline PWA — Service Worker */
const CACHE_NAME = "basira-pwa-v1";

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
  "./vendor/fonts/noto-nastaliq-urdu-arabic-400-normal.woff2",
  "./vendor/fonts/noto-nastaliq-urdu-arabic-700-normal.woff2",
  "./model/model_card.json",
  "./icons/icon-192.png",
  "./icons/icon-512.png"
];

const OPTIONAL_ASSETS = ["./model/model.onnx"];

self.addEventListener("install", (event) => {
  event.waitUntil(
    caches.open(CACHE_NAME).then(async (cache) => {
      await cache.addAll(CORE_ASSETS);
      for (const url of OPTIONAL_ASSETS) {
        try {
          const resp = await fetch(url);
          if (resp.ok) {
            await cache.put(url, resp);
          }
        } catch (_err) {
          // model.onnx may be added later; skip gracefully during install
        }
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
