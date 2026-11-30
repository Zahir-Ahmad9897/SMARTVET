# SmartVet app (Android, phase 1)

Offline app: cattle photo -> SSDLite animal crop (whole photo for close-ups) -> 2 MobileNetV4 classifiers (6 heads) -> Healthy / possible FMD / possible LSD / refer / retake -> guided conversation for farmer, vet or student.

- Same pipeline and numbers as notebook 07c-H (`smartvet/data/clean.py` phone_* functions, `smartvet/eval/safety.py` decide). No OCR at inference.
- Image code (`ImageOps.kt`) copies Pillow bilinear (fixed point) and cv2 INTER_LINEAR exactly enough to be unit-tested on the JVM.
- Conversation: answers come only from `assets/cards.json` (facts from WOAH/FAO pages, no doses). All cards are DRAFT (`vet_checked: false`) until the project vet reviews them. Danger words -> "call a vet now"; unknown or out-of-scope questions -> "ask a vet". No language model in phase 1.
- The APK holds no model or data (public repo). Load `phone_pack_v2.zip` (private HF `nb07c_H/`) once in the app.
- Settings -> Self-test: the 48 check photos must give the same box and decision as Python (pass = 98% per mode) and report the time per photo.
- Built and unit-tested by GitHub Actions (`ci/phone_app.yml`, copied to the repo root `.github/workflows/`). Download: release **smartvet-app**, file `SmartVet.apk`.
