# SmartVet app (Android, phase 1 + phase 2 lab + phase 3 chat + 0.6 sidebar / photos in chat / update)

Offline app: cattle photo -> SSDLite animal crop (whole photo for close-ups) -> 2 MobileNetV4 classifiers (6 heads) -> Healthy / possible FMD / possible LSD / refer / retake -> guided conversation for farmer, vet or student.

- Same pipeline and numbers as notebook 07c-H (`smartvet/data/clean.py` phone_* functions, `smartvet/eval/safety.py` decide). No OCR at inference.
- Image code (`ImageOps.kt`) copies Pillow bilinear (fixed point) and cv2 INTER_LINEAR exactly enough to be unit-tested on the JVM.
- Conversation: answers come only from `assets/cards.json` (facts from WOAH/FAO pages, no doses). All cards are DRAFT (`vet_checked: false`) until the project vet reviews them. Danger words -> "call a vet now"; unknown or out-of-scope questions -> "ask a vet". No language model in phase 1.
- The APK holds no model or data (public repo). Load `phone_pack_v2.zip` (private HF `nb07c_H/`) once in the app.
- Settings -> Self-test: the 48 check photos must give the same box and decision as Python (pass = 98% per mode) and report the time per photo.
- Built and unit-tested by GitHub Actions (`ci/phone_app.yml`, copied to the repo root `.github/workflows/`). Download: release **smartvet-app**, file `SmartVet.apk`.

## Phase 2: Model lab (Settings -> Model lab; tests only, farmers never see it)

- **Meaning search**: all-MiniLM-L6-v2 int8 ONNX (23 MB, Apache-2.0; since 0.6 downloaded once by the app, not inside the APK) matches a typed question to a fact card by meaning. `assets/bench_questions.json` (33 questions, our own UNVERIFIED labels) compares it with the phase 1 keyword search, for several cut-offs (`tau`; below it -> "ask a vet"). Safety rules (danger / out of scope) always run first.
- **Small language model**: llama.cpp (tag v1.1.0, cloned by CI, JNI in `app/src/main/cpp/`). The user copies a `.gguf` file into the app. The test measures load time, speed at 2/4/6 threads, memory, and 12 grounded answers (role farmer, greedy = temperature 0, thinking off). Facts = the 2 best-matching cards.
- **Guardrail checks** (`Grounding.kt`) on every answer: numbers not in the facts, drug or dose words, other disease names, contradicting the photo result, empty answer; "I don't know" when the facts lack the answer. In phase 3 a failed check shows the card itself instead of the model's words.

## Phase 3: chat (ready questions + typed questions)

- ChatGPT-style screen: messages, ready-question chips above the input (tap = the fact card at once, no model), typed questions answered by the on-phone model, streamed word by word. The chat is saved with the result in History.
- Typed question (`Chat.kt`): safety rules first (danger -> call a vet now, out of scope -> ask a vet); then meaning search; no card above `tau` -> "ask a vet" (a short follow-up like "how long?" is retried together with the previous question). Otherwise the model answers from the 2 best cards.
- While the answer is written, a drug/dose word, another disease or a contradiction of the photo result stops it at once; at the end the full check also runs (new numbers). Failed check -> the fact card is shown instead, with the reason. "I don't know" -> the cards are offered as chips.
- Settings -> Chat AI: choose the .gguf file or AI off (then typed questions get the closest fact card). Model lab saves the measured best `tau` and thread count for the chat.
- Loading a wrong file as the model pack no longer deletes the working pack (unpacks to `pack_new`, swaps only if valid).
- Chat without a photo: Home -> "Ask a question (no photo)" (result `none`): general FMD/LSD questions; the model is told no photo was checked, and an answer that says the user's animal has / does not have a disease fails the check.
- History -> "Share all chats": one JSON file. Each check has id `r<time>` (photo file `<time>.jpg`, as in the export zip) and `from` = `photo_model` or no photo; each message has id `r<time>-m<n>` and `from` (user_typed, user_tapped, card_ready_question, card_safety_rule, card_no_match, card_ai_off, ai, ai_idk, card_after_failed_ai_check, error), with the cards used, model, tokens, time, check flags and the hidden AI text when a check failed.

## 0.6: ChatGPT-style app, photos in the chat, in-app update

- One screen: chat. Sidebar (≡): new chat, all chats (tap = open, long-press = rename / delete), answers for farmer / vet / student, chat AI (off or a .gguf), photo check mode, load model pack, check for update, share all chats, export zip, self-test, model lab. "+" starts a new chat. The last chat opens on start.
- 📎 in the message box: take or choose a photo; it is checked in the chat (photo bubble + result bubble + first fact card), and later questions are about the latest photo. A chat can hold several photos. Chats from 0.5 still open (their photo is shown at the top).
- Storage: `filesDir/history/history.json` (one entry per chat, `Sessions.kt`) + photos, app storage (not cache, which Android may clear).
- **Interim not-cattle check** (`Gate.kt`, UNVERIFIED): the photo model only knows FMD / LSD / Healthy, so any photo (a person, a dog) got one of them. Now: if the SSDLite detector finds no cattle-type box but a sure (score >= 0.6), large (>= 20% of the photo) box of another COCO class, the app asks for a new photo and does not show the model's result. Close-ups where the detector sees nothing still pass, so landscapes, documents or skin of other animals are NOT caught. The self-test reports how many of the 48 cattle check photos it wrongly rejects. A real cattle check needs its own model, measured on Kaggle.
- **Update** (`Updater.kt`): menu -> Check for update reads `version.json` from release `smartvet-app` and downloads only what changed: the APK (only when the code changed), `cards.json` (fact cards, a few KB; used if its `version` is higher than the APK's), the MiniLM files (once). Internet is used only on that screen (permissions INTERNET + REQUEST_INSTALL_PACKAGES).
- **Signing**: CI signs with one permanent key (repo secrets `SIGNING_KEYSTORE_B64`, `SIGNING_PASSWORD`; local backup `phone_app/signing/`, git-ignored) and checks the certificate (CN=SmartVet app). versionCode = 100 + CI run number. Until 0.5 every build had a random key, so 0.6 must be installed once after uninstalling 0.5.

## 0.7: animal check (species gate) before the disease model
- **Why:** the disease model only knows FMD / LSD / Healthy cattle, so a photo of a person came out as "possible LSD".
- **What:** `SpeciesGate.kt` runs the gate of notebook 07i (`gate_pack_v1.zip`: MobileCLIP2-S0 image encoder + linear head + centroids, 44 MB ONNX) first. cattle -> disease model; buffalo -> disease model with a warning; goat / dog / other animal -> "only cattle for now"; person / object / unknown -> "take a new photo". Labels, cut-offs and routes come from `gate.json` (no code change for a new species).
- **Load it:** menu -> Load animal check, choose `gate_pack_v1.zip` (HF `smartvet-sg-results/nb07i_v2/`). Without it the app uses the weak 0.6 detector rule.
- **Status: provisional** (EXPERIMENTAL RESULT, notebook test photos): people sent to the disease model 0/54, unseen junk 0.5%, look-alike animals 3.8%; real cattle wrongly asked for a new photo 1.8% (own photos), 4.9% (other sources; the notebook's limit was 3%).
- **Self-test** now also reports: same label as the notebook on the gate's check photos, cattle check photos wrongly rejected, gate time on this phone. **Phone speed and memory are UNVERIFIED until that report is run.**

