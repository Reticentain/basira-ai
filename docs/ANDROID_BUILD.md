# Building the Basira AI Android APK (No Android Studio Needed)

This guide explains how to build a standalone offline Android `.apk` using GitHub Actions. All model weights, ONNX Runtime Web WASM, OpenCV.js, and fonts are bundled inside the APK, and the app runs without internet permission.

## Step-by-step clicks on GitHub (or on a Fork)

1. **Open your repository** (or your fork) on GitHub in a web browser.
2. Click the **Actions** tab at the top of the repository page.
   - *If this is a newly forked repository and GitHub asks to enable workflows:* click the green **"I understand my workflows, go ahead and enable them"** button.
3. In the left sidebar under *All workflows*, click **Build Android Debug APK**.
4. On the right side of the blue banner (*"This workflow has a workflow_dispatch event trigger"*), click the **Run workflow** dropdown button.
5. Keep **Use workflow from** set to `Branch: main` (or your active branch), then click the green **Run workflow** button.
6. Refresh the page after a few seconds and click the new **Build Android Debug APK** run at the top of the list.
7. Wait for the **Build Basira AI Debug APK** job to finish with a green checkmark (usually 3–5 minutes).
8. Scroll down to the **Artifacts** section at the bottom of the run summary page and click **`basira-ai-debug-apk`** to download the `.zip` file.
9. Unzip the downloaded file to get `app-debug.apk`.

## Installing on an Android Phone

1. Copy `app-debug.apk` to your Android phone (or download it directly on the phone).
2. Tap `app-debug.apk` in your phone's file manager.
3. If Android asks, allow **Install unknown apps** for your file manager/browser, then tap **Install**.
4. Open **Basira AI** — it works completely offline with no internet permission required.

## Capacitor WebView WASM Verification Notes
- `android-app/capacitor.config.json` sets `server.androidScheme: "https"` so Capacitor's `WebViewAssetLoader` serves local files from `https://localhost/` with proper MIME types (`application/wasm` for `.wasm`).
- `app/js/app.js` sets `window.ort.env.wasm.wasmPaths = new URL("./vendor/ort/", document.baseURI).href` and `window.ort.env.wasm.numThreads = 1` (single-threaded WASM requires no `SharedArrayBuffer` / COOP-COEP headers).
