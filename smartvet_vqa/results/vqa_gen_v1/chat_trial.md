# Wording trial of the VQA questions (2026-12-13)

Nine pilot photos (3 per class) were looked at in the Claude chat with question draft 1.
This is not data: the reader knew the class names, and a chat cannot be repeated. It only tests the wording.
The photos were the fixed photos without the text blur.

| Photo | What was seen | Problem with draft 1 | Change in draft 2 |
|---|---|---|---|
| p00 | Muzzle close-up, blue-green substance on the muzzle and dripping, mouth closed | Lips are seen from outside, so "mouth visible" was unclear; muzzle lesions had no question; coloured drops look like drooling | Mouth = open mouth only; blister and erosion questions also cover the muzzle; rule and question for things put on the animal |
| p03 | Whole animal far away, 256 px, skin looks smooth | "No" and "cannot tell" not separated for a small photo | Rule: too small, dark or blurred = cannot tell |
| p01 | White bull with brown coat spots, lying; small word in the photo | Coat spots could be called nodules; lying counted as "unable to rise" | Coat pattern rule; posture question for standing animals only |
| p02 | Two feet, red sore above the claws | None | None |
| p07 | Two calves, faces close | Which animal to answer for | Rule: the animal that fills most of the photo; question "how many animals" |
| p04 | Black and white cow, standing | None | None |
| p06 | Dark shed, hand on the nose rope, saliva strings | None | Drooling wording: strings or foam, not water or medicine |
| p11 | Calf with red, wrinkled skin and thin hair | Fits no sign question well | Free field "anything else abnormal" |
| p05 | Red zebu bull with hump | Hump or dewlap could be called a swelling | Lymph node wording: not the hump, not the dewlap |

Other findings:
- 6 of the 9 photos are 256 to 336 pixels wide. Many sign questions will get "cannot tell" on such photos.
- Photo x03145 (p01, Healthy, val) shows a small word that is not in `mask_plan.csv`. To check with the text tools.
- p03 and p07 are in the LSD folder, but no skin lump is visible at this size. Folder labels of val are unverified.
