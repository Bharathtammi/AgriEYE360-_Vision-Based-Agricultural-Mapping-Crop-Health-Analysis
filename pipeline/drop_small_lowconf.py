"""
Remove SMALL bolls the model is unsure about (13 Dec 2026, user: "remove the tags which are giving less confidence,
considering below 90 px"). Counting only uses near bolls >= 90 px, so far bolls the model cannot see only confuse it.

A hand label is removed when: longer side < 90 px (1440 view) AND the best y11 box of the same class on it is < 0.25
(the counting cut-off; cached predictions of build_open_rule_review round 2).
  train      : label removed and the spot painted grey (like every other hidden boll - an unlabelled visible boll
               would teach the model "this is background")
  valid/test : label moved to the ignore zones (counts neither way)
A small boll that touches a near label (>= 90 px) is left alone (grey paint would cover part of the near boll).

  python drop_small_lowconf.py          # dry run: counts only
  python drop_small_lowconf.py write    # apply (labels, ignore zones and train images backed up first)
No training.
"""
import json
import shutil
import sys
from datetime import datetime
from pathlib import Path

from PIL import Image, ImageDraw

import train_visit as T
import eval_roboflow_detect as E

ROOT = Path(__file__).resolve().parent
V = T.HOME / "data_native"
PRED = ROOT / "agrieye_output" / "boll_review" / "open_rule_2" / "predictions.json"
NEAR, CUT, GREY = 90, 0.25, (114, 114, 114)


def side(b):
    return max(b[2] - b[0], b[3] - b[1])


def conf(c, b, pr):
    cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
    return max([s for pc, s, pb in pr if pc == c and (E.iou(b, pb) >= 0.3 or (
        pb[0] <= cx <= pb[2] and pb[1] <= cy <= pb[3] and side(pb) < 2 * side(b)))] + [0])


def main(write):
    P = json.loads(PRED.read_text(encoding="utf-8"))
    stamp = f"{datetime.now():%Y%m%d_%H%M%S}"
    if write:
        for s in ("train", "valid", "test"):
            shutil.copytree(V / s / "labels", V / s / f"labels_before_small_lowconf_{stamp}")
            if (V / s / "ignore").exists():
                shutil.copytree(V / s / "ignore", V / s / f"ignore_before_small_lowconf_{stamp}")
    imgbk = V / "train" / f"images_before_small_lowconf_{stamp}"
    for s in ("train", "valid", "test"):
        n = dict(removed=0, open=0, closed=0, kept_touching_near=0)
        for f in sorted((V / s / "images").glob("*.jpg")):
            lf = V / s / "labels" / f"{f.stem}.txt"
            if not lf.exists():
                continue
            lines = [l for l in lf.read_text().splitlines() if l.strip()]
            g = E.ground_truth(lf, 1440, 1440); pr = P.get(f"{s}/{f.name}", [])
            drop = []
            for j, (c, b) in enumerate(g):
                if side(b) >= NEAR or conf(c, b, pr) >= CUT:
                    continue
                if any(side(ob) >= NEAR and E.iou(b, ob) > 0 for k, (oc, ob) in enumerate(g) if k != j):
                    n["kept_touching_near"] += 1; continue
                drop.append(j); n["removed"] += 1; n["open" if c == 0 else "closed"] += 1
            if not drop or not write:
                continue
            if s == "train":
                imgbk.mkdir(exist_ok=True); shutil.copy2(f, imgbk / f.name)
                im = Image.open(f).convert("RGB"); k = im.width / 1440; d = ImageDraw.Draw(im)
                for j in drop:
                    d.rectangle([v * k for v in g[j][1]], fill=GREY)
                im.save(f, quality=95)
            else:
                igf = V / s / "ignore" / lf.name; igf.parent.mkdir(exist_ok=True)
                ig = [l for l in igf.read_text().splitlines() if l.strip()] if igf.exists() else []
                igf.write_text("\n".join(ig + [lines[j] for j in drop]) + "\n", encoding="utf-8")
            lf.write_text("\n".join(l for j, l in enumerate(lines) if j not in drop) + "\n", encoding="utf-8")
        print(s, n)
    if write:
        print(f"backups: labels_before_small_lowconf_{stamp} (+ ignore_...) in each split, {imgbk.name} in train")


if __name__ == "__main__":
    main(len(sys.argv) > 1 and sys.argv[1] == "write")
