# Expression Labelling Guide (DRAFT — agree with the second annotator before Round 1)

We label the **facial expression that is visible in this one still image**. We do **not** label
what the person feels, how the pitch is going, or what happens next. If you recognise the
founder or remember the outcome, ignore it.

## Tool
```
uv run scripts/label_tool.py --annotator <your-name>
```
Tags first (toggle), then the label key saves and moves on. `b` goes back, `q` quits (progress
is saved; re-run to resume). Sessions of 30–40 min. Expect ~3–6 s per crop.

## Labels (one per crop)

| Key | Label | Use when | Typical cues |
|---|---|---|---|
| 1 | **neutral** | No clear expression; relaxed or attentive face | Mouth closed or relaxed; brows at rest. Talking with a calm face is still neutral. |
| 2 | **happy** | Visible smile, from slight to laughing | Lip corners pulled up; cheeks raised; eyes may narrow. A polite closed-mouth smile counts. |
| 3 | **surprised** | Clear surprise / astonishment | Brows raised **and** eyes widened; often jaw dropped. An open mouth alone is **not** surprise. |
| 4 | **angry** | Clear annoyance / anger | Brows pulled down and together; lips pressed or tense; glare. |
| 5 | **other** | A clear expression that is none of the above | Sad / disappointed (inner brows up, lip corners down), disgust (nose wrinkle), contempt (one-sided lip raise), fear. |
| 0 | **uncertain** | You can't judge the expression from this image | Too blurry or dark, face mostly hidden, motion blur, mid-blink, caught mid-word so the face is distorted. |

## Tags (any number, press before the label)

| Key | Tag | Mark when |
|---|---|---|
| t | **talking** | The mouth is visibly mid-speech (open, mid-word). |
| f | **face turned** | Head turned roughly > 30° away from the camera (profile or ¾ view), or tilted strongly down/up. |
| o | **occluded** | Part of the face is hidden (hand, microphone, product, another person, hair over eyes). |

Tags still matter when you also choose a label — they are used to analyse model errors.

## Rules
1. **Judge the face, not the situation.** A founder receiving a deal may still look neutral.
2. **When torn between neutral and a weak expression**, choose the expression only if you would
   expect another annotator to see it too. Otherwise neutral.
3. **Talking ≠ surprised.** An open mouth while speaking is neutral (or happy if smiling) + `t`.
4. **Smile beats talking.** A smile while speaking is happy + `t`.
5. **Mixed expressions:** choose the strongest one. Surprised + happy (delighted) → happy if the
   smile is clear, surprised if the eyes/brows dominate.
6. **Don't balance classes.** Most crops will be neutral or happy — that is expected. Never push a
   borderline face into a rare class.
7. **Uncertain is a valid answer**, but use it for image problems, not for "hard to decide
   between two expressions" (then follow rule 2 or 5).
8. Don't go back to change earlier answers because of later crops, except for real mistakes.

## Calibration (before Round 1, both annotators together, ~1–1.5 h)
1. Read this guide together; adjust wording if you disagree.
2. Both label the same 50 crops separately (`--only-order 1-50`), compare, discuss every
   disagreement, and update the rules above.
3. Pick **30–50 agreed example crops** (a few per label and tag, incl. hard cases) and list them
   below with a one-line reason.

## Agreed examples
_To be filled in after calibration: face_id — label/tags — why._

## Changes log
| Date | Change |
|---|---|
| 4 Nov 2026 | Draft created |
