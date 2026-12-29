# AgriEYE 360 handover (14 Dec 2026)

Online copy (kept up to date): https://claude.ai/artifact/VEDk24cBwcPmApTCWWyRM3

Claude: read this file before doing anything in this folder.

## Project
Cotton thesis: count open / closed bolls and judge leaf health from 360° field photos
(plants P01–P12, visits 31 Jul, 4 Aug, 6 Aug, 20 Aug 2026). Goal: above 90% on every recognition task.

| Task | Model in use | File |
| --- | --- | --- |
| Boll detection | YOLO11n "y11", 800 px, 3×3 grid prediction, cut-off 0.10 | agrieye_output/boll_detector/boll_det/weights/best.pt |
| Leaf finding | YOLO11n-seg "leaf_seg", conf 0.3 | disease_autolabel/models/leaf_seg/weights/best.pt |
| Leaf disease | YOLO11n-cls "v2", 224 px, diseased at p ≥ 0.6 | disease_autolabel/models/disease_cls/weights/best.pt |
| Leaf disease (new, not in use) | YOLO11n-cls "field3": diseased / healthy / not_leaf | disease_autolabel/models/disease_cls_field3/weights/best.pt |

## Scores
| Check | Result |
| --- | --- |
| Near bolls found (≥90 px), fair12 / test16 / valid | 91% / 94% / 99% |
| Boll boxes right, fair12 / test16 / valid | 74% / 80% / 86% |
| leaf_seg recall / precision | 66% / 64% |
| "Diseased" calls right on 165 field test leaves, v2 / field3 | 34% / 39% |

Training curves show labels and data limit the scores, not training length.

## Known problems
- Boll labels were cleaned on 13 Dec 2026; y11 has not been retrained on them yet.
- The old 970 "diseased" crops in dataset_cls (and inside dataset_cls_field3/train/diseased) include
  shaded, reddish, purple, dry and fragment crops the user judged healthy or not a leaf.
- field3's best epoch was chosen on a validation set that is 88% old pictures.

## Open decisions (ask the user)
- Planned new disease model: Fusarium wilt, leaf curl virus, bacterial blight × mild / moderate / critical,
  plus healthy, not a leaf, other. Severity rules still to confirm (see online copy).
- Yellowing with no spots, and dry or dead leaves: which class?
- Has leaf curl been seen in the field photos?
- Which public cotton disease dataset to use (check licence).
- Boll test picture P02 20 Aug E (card #98): one open boll or two.

## Suggested models on the RTX 5060
Bolls YOLO11m at 1024 px; leaf outlines YOLO11s-seg / m-seg at 1024 px; leaf disease YOLO11s-cls at 320 px.

## Working rules
- Never train without explaining the change first and getting a fresh "train" for that run.
- Never switch the active boll detector or disease model without the user's yes.
- Always give full paths (C:\AgriEYE\...), never relative ones.
- Use C:\AgriEYE\.venv\Scripts\python.exe. The user runs commands in cmd, one line at a time, no leading &.
- Roboflow API key only in the ROBOFLOW_API_KEY environment variable, never in files, chat or GitHub.
- No sam3.pt or unfinished models on GitHub (public repo). Claude does not commit or push.
- Check for running python processes before training; stop only processes Claude started.
- Ask decisions in plain text.
