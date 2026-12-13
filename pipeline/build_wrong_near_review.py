"""
WRONG-BOX REVIEW for near bolls (judge what is in the box, not the model).

Every box the active detector (YOLO11n, 3x3 grid, cut-off 0.25) COUNTS under the near-boll rule (box >= 90 px in the
1440 view) that does not match a hand-labelled near boll of the same class gets a card (test + valid pictures).
Red box = the model's box. Blue box (if any) = the hand label the box centre falls in.
  open    : a real OPEN boll   -> added to the labels (or the blue label's class is set to open)
  closed  : a real CLOSED boll -> added to the labels (or the blue label's class is set to closed)
  unclear : can't tell         -> the box goes into the ignore zones (counts neither way)
  not_boll: leaf, flower, nothing, or a second box on a boll already counted -> no change (stays a model mistake)
  skip    : no change

  python build_wrong_near_review.py          # review page
  python build_wrong_near_review.py write    # apply answers (labels + ignore backed up first)
  --round 2   -> boll_review/wrong_near_2, boll_wrong_near_2_answers.csv (a fresh review after earlier fixes)
Boxes are taken AFTER train_visit.drop_weak (as agrieye.py counts). Blue = every hand label near the box, grey = ignore zones.

Page   : agrieye_output/boll_review/wrong_near/review.html
Answers: 'Download answers' saves boll_wrong_near_answers.csv in Downloads.
No training.
"""
import argparse
import csv
import json
import shutil
from datetime import datetime
from pathlib import Path

from PIL import Image, ImageDraw

import train_visit as T
import eval_roboflow_detect as E
import build_missed_test_review as M

ROOT = Path(__file__).resolve().parent
V = T.HOME / "data_native"
OUT = ROOT / "agrieye_output" / "boll_review" / "wrong_near"
CONF, MIN_PX = 0.25, 90
CSV_NAME = "boll_wrong_near_answers.csv"
NAMES = {0: "OPEN", 1: "CLOSED"}


def side(b):
    return max(b[2] - b[0], b[3] - b[1])


def inside(b, z):
    cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
    return z[0] <= cx <= z[2] and z[1] <= cy <= z[3]


def build():
    OUT.mkdir(parents=True, exist_ok=True); (OUT / "crops").mkdir(exist_ok=True)
    items = []
    for sp in ("test", "valid"):
        D = V / sp
        P = {k: T.drop_weak([x for x in v if x[1] >= CONF]) for k, v in T.predict(V / "runs" / "y11", D / "images", 800, False, False, 3).items()}
        for img in sorted((D / "images").glob("*.jpg")):
            g = E.ground_truth(D / "labels" / f"{img.stem}.txt", 1440, 1440)
            igf = D / "ignore" / f"{img.stem}.txt"
            ig = [b for c, b in E.ground_truth(igf, 1440, 1440)] if igf.exists() else []
            clear = [j for j, (c, b) in enumerate(g) if side(b) >= MIN_PX]
            skip = [g[j][1] for j in range(len(g)) if j not in clear] + ig
            used = set()
            for c, s, b in sorted([x for x in P.get(img.stem, []) if x[1] >= CONF and side(x[2]) >= MIN_PX], key=lambda x: -x[1]):
                hit = [j for j in clear if j not in used and g[j][0] == c and inside(b, g[j][1])]
                if hit:
                    used.add(hit[0]); continue
                if any(inside(b, z) for z in skip):
                    continue
                other = [j for j in clear if inside(b, g[j][1])]
                if other and g[other[0]][0] == c:
                    why, lab = f"model: {NAMES[c]} {100 * s:.0f}% - a second box on a {NAMES[c].lower()} boll already counted", None
                elif other:
                    lab = other[0]
                    why = f"model: {NAMES[c]} {100 * s:.0f}% - hand label (blue) says {NAMES[g[lab][0]]}"
                else:
                    why, lab = f"model: {NAMES[c]} {100 * s:.0f}% - no hand label here", None
                items.append(dict(split=sp, view=img.name, cls=c, conf=s, box=list(b), why=why,
                                  label_box=list(g[lab][1]) if lab is not None else None,
                                  label_cls=g[lab][0] if lab is not None else None,
                                  fair=not img.stem.startswith("P01_2026-07-31"),
                                  all_labels=[list(gb) for gc, gb in g], ignore=[list(z) for z in ig]))
    for i, x in enumerate(items):
        im = Image.open(V / x["split"] / "images" / x["view"]).convert("RGB"); k = im.width / 1440
        x1, y1, x2, y2 = [v * k for v in x["box"]]
        r = side((x1, y1, x2, y2)) * 1.6 + 40 * k; cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        fr = (int(max(0, cx - r)), int(max(0, cy - r)), int(min(im.width, cx + r)), int(min(im.height, cy + r)))
        cr = im.crop(fr); d = ImageDraw.Draw(cr); w = max(3, int(2 * k))
        for z, col, ww in [(z, (160, 160, 160), max(2, w // 2)) for z in x.get("ignore", [])] + \
                [(z, (30, 120, 255), w if z == x["label_box"] else max(2, w // 2)) for z in x.get("all_labels", [])]:
            a = [v * k for v in z]
            d.rectangle((a[0] - fr[0], a[1] - fr[1], a[2] - fr[0], a[3] - fr[1]), outline=col, width=ww)
        d.rectangle((x1 - fr[0], y1 - fr[1], x2 - fr[0], y2 - fr[1]), outline=(255, 40, 40), width=w)
        cr.thumbnail((420, 420)); cr.save(OUT / "crops" / f"{i}.jpg", quality=88)
    (OUT / "items.json").write_text(json.dumps(items), encoding="utf-8")
    page = (M.PAGE.replace("Missed-boll review (test)", "Wrong-box review (near bolls)")
            .replace("Missed bolls (test): judge the BOLL in the YELLOW box, not the model",
                     "Model boxes that did not match a hand label: what is in the RED box? (blue = hand labels, grey = ignore zones)")
            .replace("""<b>clear</b> = you can clearly see it is a boll (stays, counts as a model miss) &nbsp;|&nbsp;
<b>unclear</b> = hidden, blurred, cut off, can't tell (moved to ignore zones) &nbsp;|&nbsp; <b>not a boll</b> = wrong label (deleted).
Keys: click a card, then 1 clear, 2 unclear, 3 not a boll, 4 skip.""",
                     """<b>open</b> / <b>closed</b> = a real boll of that kind (label added, or the BLUE hand label's class corrected) &nbsp;|&nbsp;
<b>unclear</b> = can't tell (ignore zone) &nbsp;|&nbsp; <b>not a boll</b> = leaf, flower, nothing, or a 2nd box on one boll (model mistake, no change).
Keys: click a card, then 1 open, 2 closed, 3 unclear, 4 not a boll, 5 skip.""")
            .replace('OPTS=[["clear","clear"],["unclear","unclear"],["not_boll","not a boll"],["skip","skip"]]',
                     'OPTS=[["open","open boll"],["closed","closed boll"],["unclear","unclear"],["not_boll","not a boll"],["skip","skip"]]')
            .replace('"1234".indexOf', '"12345".indexOf'))
    (OUT / "review.html").write_text(page.replace("__ITEMS__", json.dumps(
        [dict(view=x["split"] + "/" + x["view"], why=x["why"]) for x in items])
    ).replace("__CSV__", CSV_NAME).replace("__KEY__", OUT.name + "_review_v1"), encoding="utf-8")
    print(f"{len(items)} wrong boxes (test {sum(x['split'] == 'test' for x in items)}, "
          f"valid {sum(x['split'] == 'valid' for x in items)})")
    print(f"Open in your browser: {OUT / 'review.html'}")


def yolo(c, b):
    return f"{c} {(b[0] + b[2]) / 2880:.6f} {(b[1] + b[3]) / 2880:.6f} {(b[2] - b[0]) / 1440:.6f} {(b[3] - b[1]) / 1440:.6f}"


def write():
    f = OUT / "answers.csv"
    src = Path.home() / "Downloads" / CSV_NAME
    if src.exists() and (not f.exists() or src.stat().st_mtime > f.stat().st_mtime):
        shutil.copy2(src, f)
    if not f.exists():
        raise SystemExit(f"No answers yet: save them with 'Download answers' (-> {src})")
    items = json.loads((OUT / "items.json").read_text(encoding="utf-8"))
    ans = {int(r["id"]): r["answer"] for r in csv.DictReader(open(f, encoding="utf-8"))}
    stamp = f"{datetime.now():%Y%m%d_%H%M%S}"
    for sp in ("test", "valid"):
        (V / sp / "ignore").mkdir(exist_ok=True)
        shutil.copytree(V / sp / "labels", V / sp / f"labels_before_wrong_review_{stamp}")
        shutil.copytree(V / sp / "ignore", V / sp / f"ignore_before_wrong_review_{stamp}")
    n = dict(added=0, class_fixed=0, to_ignore=0, already_done=0)
    for i, x in enumerate(items):
        a = ans.get(i, "skip")
        if a not in ("open", "closed", "unclear"):
            continue
        lf = V / x["split"] / "labels" / f"{Path(x['view']).stem}.txt"; igf = V / x["split"] / "ignore" / lf.name
        lines = [l for l in lf.read_text().splitlines() if l.strip()] if lf.exists() else []
        g = E.ground_truth(lf, 1440, 1440) if lf.exists() else []
        ig = [l for l in igf.read_text().splitlines() if l.strip()] if igf.exists() else []
        if a == "unclear":
            if any(E.iou(b, x["box"]) > 0.98 for c, b in E.ground_truth(igf, 1440, 1440)) if igf.exists() else False:
                n["already_done"] += 1; continue
            ig.append(yolo(0, x["box"])); igf.write_text("\n".join(ig) + "\n", encoding="utf-8"); n["to_ignore"] += 1
            continue
        c = 0 if a == "open" else 1
        if x["label_box"]:                                # correct the class of the blue hand label
            j = next((j for j, (gc, b) in enumerate(g) if E.iou(b, x["label_box"]) > 0.98), None)
            if j is not None and g[j][0] != c:
                lines[j] = str(c) + lines[j][lines[j].index(" "):]; n["class_fixed"] += 1
            else:
                n["already_done"] += 1
        elif any(E.iou(b, x["box"]) > 0.98 for gc, b in g):
            n["already_done"] += 1
        else:
            lines.append(yolo(c, x["box"])); n["added"] += 1
        lf.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(n, f"| backups: labels_before_wrong_review_{stamp}, ignore_before_wrong_review_{stamp} in test and valid")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", nargs="?", default="build", choices=["build", "write"])
    ap.add_argument("--round", type=int, default=1)
    a = ap.parse_args()
    if a.round > 1:
        OUT = OUT.parent / f"wrong_near_{a.round}"; CSV_NAME = f"boll_wrong_near_{a.round}_answers.csv"
    write() if a.cmd == "write" else build()
