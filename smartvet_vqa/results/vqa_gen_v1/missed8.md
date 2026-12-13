# The 8 pilot photos where the student saw a sign that Sonnet did not report (2026-12-13)

Looked at by Claude in the chat, knowing the folder class (not blind, not a vet check). REASONED INFERENCE, from 8 photos.

| Photo | Folder | Size (px) | What Sonnet answered for the sign | What is in the photo (my reading) | Likely cause |
|---|---|---|---|---|---|
| p39 | LSD | 336 x 252 | skin nodules: no | a few raised bumps on the neck, among skin folds | bumps taken for skin folds |
| p38 | LSD | 336 x 336 | skin nodules: no; crusts: cannot tell | many bumps over the body, very blurred | low resolution |
| p28 | LSD | 336 x 336 | skin nodules: no | four panels in one picture, thin animal; I see no clear lump | collage; the miss itself is doubtful |
| p09 | FMD | 164 x 150 | only the eye counted as visible | a gloved hand holds the mouth open, dark tissue | very small photo, mouth not recognised |
| p26 | FMD | 252 x 336 | drooling: cannot tell | a thread of saliva at the lip | careful answer on a small photo |
| p00 | FMD | 640 x 800 | mouth erosions, drooling: cannot tell; applied substance: yes | blue-green spray around the mouth | the rule "something put on the animal is not a sign" |
| p02 | FMD | 336 x 252 | hoof lesions: cannot tell; free note: reddish rough skin above the hoof, stain or lesion unclear | orange stain, a red spot between the claws | careful answer; stain against lesion |
| p08 | FMD | 252 x 336 | drooling: no | white foam around the lips | real miss |

- On 5 of the 8 photos the answer for the sign was "cannot tell" (or the body part was not counted), not "no". The first review page showed both as "NO problem", so these 5 looked like plain misses.
- Answer "no" where a sign is visible: p39, p38, p08 (and p28, doubtful).
- 7 of the 8 photos are 336 px or smaller on the long side.

## Second run, photos enlarged (short side 768 px), 2026-12-13

EXPERIMENTAL RESULT, paid run approved by the student: `claude-sonnet-5-5_min768_rerun.csv`, 8 photos, $0.098 ($0.0122 per photo; first run $0.0100).

| Photo | Sign | First run | Enlarged |
|---|---|---|---|
| p39 | skin nodules | no | yes (neck and shoulder side) |
| p02 | hoof lesions | cannot tell | yes (top of the hoof and between the claws) |
| p38 | skin nodules | no | cannot tell |
| p08 | drooling | no | cannot tell |
| p26 | drooling | cannot tell | cannot tell |
| p00 | mouth erosions, drooling | cannot tell | cannot tell (free note: dark patches on the nose, possibly scabbing) |
| p28 | skin nodules | no | no |
| p09 | mouth | not counted as visible | not counted as visible |

- Sign now reported on 2 of 8 photos; "no" became "cannot tell" on 2; no change on 4.
- No answer "no" is left on a photo where I read a clear sign (p28 is the doubtful one).
- Limit: one run each. The model can answer differently on a second run of the same photo, so part of the change may be chance. A control (same 8 photos, original size, second run) was not done.
- The new answers were not judged by the student.
