# SmartVet app design (2026-11-30)

## Intent
One offline Android app (target: Redmi 12C) that checks a cattle photo for FMD, LSD or Healthy and then talks with the user about the result. Three users: farmer (simple, step by step), vet (technical), student (academic). The conversation is guided (safe ready answers) and also free-text (small on-phone language model).

## Goals
- Photo check offline, same decisions as the notebook (07c-H phone pipeline, 1 view, SSDLite crop, no OCR).
- After every check, a conversation in the chosen role: guided question chips + free typing.
- Every fact the app says comes from vet-checked fact cards.

## Non-goals (for now)
- Diseases other than FMD/LSD/Healthy.
- Online/cloud model.
- Drug doses or prescriptions beyond what the fact cards contain.

## Anti-goals (failure even if it "works")
- The app invents a medical fact or a treatment.
- The app says "healthy" with more certainty than the model has.
- The farmer cannot understand what to do next.

## Constraints
- Fully offline after install; no internet permission in the app.
- Redmi 12C (Helio G85, 4 GB+ RAM): photo check about 1-2 s (measured model part ~1 s).
- No blue in the UI. Screening only, not a diagnosis (shown on every result).
- Built by GitHub Actions; nothing installed on the user's PC.

## Approaches considered
- A. Guided chat only: vet-checked answers behind question chips. Tiny, instant, safe; not free conversation.
- B. On-phone language model only: free typing; 0.6-1 GB, slower, can invent facts.
- **C. Chosen: A + B.** Guided chat is the base and is always there; the language model adds free typing, answers only from the fact cards, and falls back to the guided answers when unsure.

## Design
1. Screens: Role choice (first start, changeable) -> Home (camera / gallery, photo tips) -> Checking -> Result (photo + crop box, colour card, next steps, disclaimer) -> Conversation -> History -> Settings (role, language, mode, self-test).
2. Result cards: Looks healthy (green), Possible FMD (red), Possible LSD (red), Refer to vet (orange), Retake (grey, with reason). Words, not scores; the vet role may also show the score and threshold.
3. Photo check: SSDLite ONNX -> crop (whole photo when no box: close-ups of mouth/foot/skin) -> 2 classifier ONNX -> score -> decision with the 3% threshold from phone_pack_v2. ONNX Runtime + XNNPACK, Kotlin.
4. Knowledge base (fact cards): JSON, one card per (topic x role x language). Topics per result: what is it, what to do now, isolation, care and feeding, when to call a vet, how it spreads, prevention and vaccination, signs to check, reporting. Each card has source and "vet checked" flag; cards without the flag are not shown.
5. Guided chat: after a result, chips show the next questions for that result and role; each answer ends with new chips. Works with no language model.
6. Free-text chat: small model (candidates Qwen3-0.6B, Qwen3-1.7B, Gemma 3 1B, 4-bit; runtime llama.cpp or ONNX Runtime GenAI) gets: role, photo result, the 3-5 most relevant fact cards. Rules: answer only from the cards; if not covered, say so and show the guided chips; no doses not in a card; farmer answers in short numbered steps.
7. Guardrails against made-up answers (all checked by app code, not trusted to the model):
   - Grounding: the model sees only the retrieved fact cards; if no card matches well enough, no model answer: "I don't know this, please ask a vet" + guided chips.
   - Citation required: every answer must name the card(s) it used; missing or unknown card id -> answer blocked, card text shown instead.
   - Fact check: every number, dose, drug, vaccine and disease name in the answer must appear in the cited cards; otherwise blocked -> card text shown.
   - Decision lock: the model cannot change the photo result; an answer naming a different disease or saying "healthy" against the result is blocked.
   - Scope filter: questions outside FMD/LSD/healthy cattle care (other diseases, human health, prices) -> polite refusal + suggestion to ask a vet.
   - Danger words: "animal down / not eating / many animals sick / mouth blisters spreading" -> fixed "call a vet now" card, no model text.
   - Banned phrases: "definitely", "cured", "no need for a vet", invented doses.
   - Greedy decoding (temperature 0), short answers, source card shown under every answer, disclaimer always visible.
   - Test: fixed question set per role including trick questions; vet grades; target 0 unsupported drug/dose claims and made-up fact rate reported. Guardrails reduce, not remove, the risk; the guided chat stays the fallback.
8. History stored only on the phone; optional export zip (photos + results) to collect new farm photos.

## Phases
1. App core + guided chat (English): camera, crop, decision, result cards, fact cards, history, self-test (48 check photos must match Python).
2. Language model test on the Redmi: size, memory, words/s, and answers to a fixed question set graded by the vet (made-up fact rate).
3. Free-text chat with fact-card grounding and fallback.
4. Local language (Urdu/Pashto): later, online through a speech/translation API (e.g. Whisper); not part of the offline phases now.

## Left to the builder
- Exact UI layout and wording (wording of medical content needs vet check).
- Model choice in phase 2 by measured speed/quality, not by guess.

## Calls made by Claude (check these)
- Models inside the APK (~130 MB); language model (0.6-1 GB) as a separate file loaded once.
- English (standard) only for now; local language decided by the user (2026-11-30) to come later as an online add-on.
- Fact cards drafted from official sources (WOAH, FAO) and reviewed by the project vet before use.
