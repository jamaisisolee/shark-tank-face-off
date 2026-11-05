# Expression Labelling Guide (DRAFT — agree in the calibration session before Round 1)

**Annotators:** Jan and Cecilia. Both label **all** crops, separately. Always use the same
lowercase name with `--annotator` (`jan`, `cecilia`).

We label the **facial expression that is visible in this one still image**. We do **not** label
what the person feels, how the pitch is going, or what happens next. If you recognise the
founder or remember the outcome, ignore it.

## Tool
```
uv run scripts/label_tool.py --annotator <your-name> [--round ...] [--only-order ...]
```
- Click the window once so it gets your key presses.
- Tags first (toggle, they turn green), then the label key: it **saves immediately** and shows
  the next face. `b` goes back one face (the new answer replaces the old one).
- **Pause any time:** press `q` (or Esc, or close the window). Every answer is already saved.
  To continue, run **the same command** again: it starts at the first face you haven't done.
- Sessions of 30–40 min. Expect ~3–6 s per crop.
- Your answers go to `annotations/labels/<your-name>.csv` (one file per person).

## Setup on a second laptop (Cecilia)
1. Clone the repo and check out the same branch (`jan-data-prep`).
2. Get `label_pack_label_round1.zip` from Jan (~14 MB, only the 630 crops; the full data folder
   is not needed) and unzip it **inside the repo folder**:
   `unzip label_pack_label_round1.zip -d <repo folder>` → creates `data/crops/...`
3. Install uv if needed (https://docs.astral.sh/uv/). Then, in the repo folder, use the light
   version of the command (installs only OpenCV + pandas, not the whole project):
   ```
   uv run --no-project --with opencv-python --with pandas scripts/label_tool.py --annotator cecilia ...
   ```
   (`uv run scripts/label_tool.py ...` also works but first installs the full project, incl. PyTorch.)
4. When a step is finished, send `annotations/labels/cecilia.csv` to Jan (or commit and push it:
   each person has their own file, so there are no merge conflicts).

## Who labels what

| Step | Who | Command options | Crops | Time |
|---|---|---|---|---|
| 1. Calibration (practice) | Jan and Cecilia, separately | `--round cal --only-order 1-50` | 50 | ~5 min each |
| 2. Review | together | `uv run scripts/compare_labels.py --round cal --annotators jan cecilia` | the disagreements | ~45–60 min |
| 3. Round 1 | Jan and Cecilia, separately | *(none)* | all 630 | ~1 h each, 2 sessions |
| 4. Agreement + settle disagreements | together (or a third person decides) | `compare_labels.py --round 1 --annotators jan cecilia` | the disagreements | ~30–60 min |
| 5. Round 2 (rare expressions) | decided after Round 1 | list prepared after Round 1 | ~300 | — |

- **Calibration labels are practice.** They are stored as round `cal` and not used as data.
  In Round 1 everyone labels crops 1–50 again, using the agreed rules.
- **Label on your own.** Don't discuss individual crops and don't open the other person's file
  until you have both finished the step.
- `compare_labels.py` prints agreement and Cohen's kappa, a confusion table, and makes
  `data/qc/disagreements_<round>.jpg` (every disagreeing crop with both answers) plus a `.csv`.
  It runs on Jan's laptop once both files are there.
- The final label of a crop is the one both agree on; for disagreements, the label settled in
  step 4. Faces that stay unclear are marked ambiguous.

## Labels (one per crop)

| Key | Label | Use when | Typical cues |
|---|---|---|---|
| 1 | **neutral** | No clear expression; relaxed or attentive face | Mouth closed or relaxed; brows at rest. Talking with a calm face is still neutral. |
| 2 | **happy** | Visible smile, from slight to laughing | Lip corners pulled up; cheeks raised; eyes may narrow. A polite closed-mouth smile counts. |
| 3 | **surprised** | Clear surprise / astonishment | Brows raised **and** eyes widened; often jaw dropped. An open mouth alone is **not** surprise. |
| 4 | **angry** | Clear annoyance / anger | Brows pulled down and together; lips pressed or tense; glare. |
| 5 | **sad** | Clear sadness / disappointment | Inner ends of the brows raised; lip corners pulled down; eyelids drooping; gaze down. |
| 6 | **fear** | Clear fear / anxiety | Brows raised **and pulled together** (flat, worried line); upper eyelids raised, eyes wide; lips stretched sideways. |
| 0 | **uncertain** | You can't judge the expression from this image, **or** it is clearly none of the six | Too blurry or dark, face mostly hidden, motion blur, mid-blink, caught mid-word so the face is distorted. Also the rare disgust (nose wrinkle) or contempt (one-sided lip raise). |

**Surprised vs fear** (the most similar pair): in surprise the brows are raised in a round arch
and the jaw drops loosely; in fear the brows are raised but pulled together and the lips are
stretched or tense. Not sure which → choose the one whose cues are clearest; if neither is
clear, the face is probably neutral.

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
7. **Uncertain is a valid answer**, but use it for image problems (or a clear expression outside
   the six), not for "hard to decide between two expressions" (then follow rule 2 or 5).
8. Don't go back to change earlier answers because of later crops, except for real mistakes.

## Calibration (before Round 1, Jan and Cecilia, ~1–1.5 h)
**Why only 50 crops?** Calibration is for agreeing on the rules, not for measuring agreement.
50 crops take ~5 minutes to label and already show where you read faces differently (e.g. is a
slight smile "happy" or "neutral"?). Discussing every disagreement takes most of the hour, and
more crops would mostly repeat the same discussions. Agreement itself is measured afterwards on
all 630 Round 1 crops, labelled with the final rules; measuring it on the crops you just
discussed would make it look better than it is. If you still disagree a lot after the
discussion (roughly more than 1 in 4 crops), do a second batch: `--round cal --only-order 251-300`.

1. Read this guide together; adjust wording if you disagree.
2. Both label the same 50 crops separately (`--round cal --only-order 1-50`).
3. Run `compare_labels.py --round cal --annotators jan cecilia`, open
   `data/qc/disagreements_cal.jpg`, discuss each disagreement, and update the rules above.
4. Pick **30–50 agreed example crops** (a few per label and tag, incl. hard cases) and list them
   below with a one-line reason.

## Agreed examples
_To be filled in after calibration: face_id — label/tags — why._

## Changes log
| Date | Change |
|---|---|
| 4 Nov 2026 | Draft created |
| 5 Nov 2026 | **Labels changed to six emotions**: neutral, happy, surprised, angry, sad, fear (+ uncertain); "other" removed. All earlier labels discarded, restart from calibration. |
| 5 Nov 2026 | Annotators: Jan and Cecilia both label all crops; calibration as practice round `cal`; per-person label files; setup for a second laptop |
