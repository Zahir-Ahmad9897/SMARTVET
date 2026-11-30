# SmartVet app (Android, phase 1 + phase 2 lab)

Offline app: cattle photo -> SSDLite animal crop (whole photo for close-ups) -> 2 MobileNetV4 classifiers (6 heads) -> Healthy / possible FMD / possible LSD / refer / retake -> guided conversation for farmer, vet or student.

- Same pipeline and numbers as notebook 07c-H (`smartvet/data/clean.py` phone_* functions, `smartvet/eval/safety.py` decide). No OCR at inference.
- Image code (`ImageOps.kt`) copies Pillow bilinear (fixed point) and cv2 INTER_LINEAR exactly enough to be unit-tested on the JVM.
- Conversation: answers come only from `assets/cards.json` (facts from WOAH/FAO pages, no doses). All cards are DRAFT (`vet_checked: false`) until the project vet reviews them. Danger words -> "call a vet now"; unknown or out-of-scope questions -> "ask a vet". No language model in phase 1.
- The APK holds no model or data (public repo). Load `phone_pack_v2.zip` (private HF `nb07c_H/`) once in the app.
- Settings -> Self-test: the 48 check photos must give the same box and decision as Python (pass = 98% per mode) and report the time per photo.
- Built and unit-tested by GitHub Actions (`ci/phone_app.yml`, copied to the repo root `.github/workflows/`). Download: release **smartvet-app**, file `SmartVet.apk`.

## Phase 2: Model lab (Settings -> Model lab; tests only, farmers never see it)

- **Meaning search**: all-MiniLM-L6-v2 int8 ONNX (23 MB, Apache-2.0, bundled by CI) matches a typed question to a fact card by meaning. `assets/bench_questions.json` (33 questions, our own UNVERIFIED labels) compares it with the phase 1 keyword search, for several cut-offs (`tau`; below it -> "ask a vet"). Safety rules (danger / out of scope) always run first.
- **Small language model**: llama.cpp (tag v1.1.0, cloned by CI, JNI in `app/src/main/cpp/`). The user copies a `.gguf` file into the app. The test measures load time, speed at 2/4/6 threads, memory, and 12 grounded answers (role farmer, greedy = temperature 0, thinking off). Facts = the 2 best-matching cards.
- **Guardrail checks** (`Grounding.kt`) on every answer: numbers not in the facts, drug or dose words, other disease names, contradicting the photo result, empty answer; "I don't know" when the facts lack the answer. In phase 3 a failed check shows the card itself instead of the model's words.
