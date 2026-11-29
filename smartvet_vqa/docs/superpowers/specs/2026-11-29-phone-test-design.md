# Phone test (Step 3) - design

Date: 2026-11-29. Status: waiting for approval.

## Why
The paper may claim "runs offline on a budget phone" only with numbers measured on a real phone. Target phone: Redmi 12C, 6 GB RAM / 128 GB, Android (user's own phone).

## Goals
1. Same decisions on the phone as in the 07c-D notebook, on the 96 check photos (pass: >= 98% same).
2. Measured on the phone: time per photo (median, p90), first-load time, memory (peak PSS), file sizes.
3. Smaller versions: fp16 and static (calibrated) INT8, each with its own decision check.

## Non-goals (v1)
- Camera / gallery screen, photo tips, farmer UI (later).
- Phone version of the cleaning step (text mask + animal crop): separate step after v1. v1 feeds the already-cleaned check photos.
- iPhone.

## Anti-goals
- Claiming phone speed or accuracy from Kaggle numbers.
- Putting private data or model files into the public GitHub repo or a public APK.

## Constraints
- Nothing installed on the user's laptop. The APK is built by GitHub Actions; models are made on Kaggle CPU (no GPU quota).
- Model and test photos stay private: the APK contains no model or data.

## Approaches considered
- **A. Native Android app (Kotlin + ONNX Runtime Android), built by GitHub Actions - chosen.** Real on-device runtime, valid for a paper. User only installs the APK.
- B. Browser page (onnxruntime-web): no install, but browser speed is not native app speed; weaker claim.
- C. ONNX Runtime benchmark tool via adb/Termux: needs adb on a laptop or command-line work on the phone; no decision check.

## Design
1. **07c-F (Kaggle, CPU only)** builds `phone_pack.zip` on HF (private):
   - fp32 ONNX (from 07c-E), fp16 ONNX (float16 weights, float32 input/output), static INT8 ONNX (QDQ, calibrated on internal val_fit photos, never test photos);
   - each variant checked against the notebook on the 96 check photos in Python first (decision agreement, max score difference);
   - the 96 check photos as lossless PNG (384 x 384, already resized and cropped, recovered from 07c-D `check_batch.npz`), so the phone test checks the model runtime, not image resizing;
   - `expected.json` (notebook score + decision per photo) and `config.json` (members, score constants, thresholds).
2. **Android app "SmartVet Test"** (one screen):
   - "Load pack": the user picks `phone_pack.zip` (downloaded from HF in the phone browser while logged in); unzipped into app storage.
   - "Run test" for each variant (fp32 / fp16 / int8) and runtime option (CPU, CPU + XNNPACK): 3 warm-up runs, then the 96 photos; score and decision computed in Kotlin exactly as in 07c-D.
   - Shows and shares a JSON report: device model, Android version, variant, match % vs notebook, max score difference, median / p90 ms per photo, model load time, peak memory.
3. **GitHub Actions** builds the debug APK on every push to `phone_app/`; the APK is downloaded from the workflow run.

## Left to the builder
Kotlin layout details, Gradle versions, exact ONNX Runtime version, the QDQ settings that keep agreement >= 98%.

## Risks
- Static INT8 may still change decisions: then report it and use fp16 or fp32.
- XNNPACK may not support some operators: then CPU-only numbers are reported.
- APK on a public repo's Actions page is public: acceptable because it holds no model or data.
