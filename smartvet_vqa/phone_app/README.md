# SmartVet phone test (Android)

One-screen app that runs the frozen 07c-D model on the 96 check photos and reports: same decision as the notebook (%), time per photo, load time, peak memory, for fp32 / fp16 / INT8 and CPU / CPU + XNNPACK.

- Built by GitHub Actions (`ci/phone_app.yml`, copied to the repo root `.github/workflows/`). Download: release **phone-test**, file `SmartVetTest.apk`.
- The app contains no model or data. It reads `phone_pack.zip` (made by notebook `07c_F_phone_pack`, private on Hugging Face `nb07c_F/`).
- Use: install the APK -> 1. Load pack -> 3. Run ALL -> 4. Share report.
- Score and decision: `Scoring.kt`, same formulas as `smartvet/eval/safety.py` (`logit_sick`, `decide`) and 07c-D.
