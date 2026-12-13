"""
OPTION A - more open bolls: DIAGONAL views (NE SE SW NW) of the 20 Aug TRAINING photos (open bolls are common then).
Same panoramas, same projection as slice_native.py (90 deg FOV, level, native size), turned 45 deg: the bolls sit in new
places in the picture. Only TRAIN photos -> nothing from valid / test leaks in.

  python build_diag_review.py            # 1) cut the views  2) YOLO11n pre-labels  3) review page (same page as the label review)
  python build_diag_review.py write      # your answers -> data_native/train (new pictures + labels, backup first)

Pre-labels: boll_det (YOLO11n) boxes >= 0.4 shown as labels (check them: click = hidden/unclear, right-click = open<->closed);
            0.15 - 0.4 shown dashed as suggestions (click: not a boll -> open -> closed -> hidden). Drag = draw a missed boll.
Rule as before: hidden/unclear bolls are painted grey (114) and not labelled.
Page: agrieye_output/boll_review/diag/review.html   Answers: Downloads/diag_review_answers.csv
No training.
"""
import csv
import json
import math
import shutil
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

from PIL import Image, ImageDraw

import agrieye as A
import build_label_review as L
import train_visit as T

ROOT = Path(__file__).resolve().parent
V = T.HOME / "data_native"
MAN = ROOT / "agrieye_output" / "pov_native" / "manifest.csv"
SRC = ROOT / "AgriEye 360 field data" / "Data set" / "overall dataset"
OUT = ROOT / "agrieye_output" / "boll_review" / "diag"
MODEL = T.HOME / "boll_det" / "weights" / "best.pt"
DIAG = {"NE": 45, "SE": 135, "SW": 225, "NW": 315}
DATE = "2026-08-20"
SURE, LOW, MIN_PX = 0.4, 0.15, 16


def photos():
    """{photo stem: source panorama} for the 20 Aug photos in data_native/train."""
    train = {p.stem.rsplit("_", 1)[0] for p in (V / "train" / "images").glob("*.jpg")}
    out = {}
    for r in csv.DictReader(open(MAN, encoding="utf-8")):
        stem = Path(r["view"]).stem.rsplit("_", 1)[0]
        if stem in train and f"_{DATE}_" in stem:
            out[stem] = SRC / r["source"]
    return out


def cut():
    A.Image.MAX_IMAGE_PIXELS = None
    (OUT / "img").mkdir(parents=True, exist_ok=True)
    views = []
    for stem, src in sorted(photos().items()):
        todo = [d for d in DIAG if not (OUT / "img" / f"{stem}_{d}.jpg").exists()]
        if todo:
            m = A.read_meta(src); img = A.imread(src)
            heading = float(m["heading"]) if m["heading"] is not None else 0.0
            size = int(round(img.shape[1] / math.pi))
            for d in todo:
                yaw = ((DIAG[d] - heading + 180) % 360) - 180
                A.imwrite(OUT / "img" / f"{stem}_{d}.jpg", A.equirect_to_perspective(img, 90, yaw, 0, size), 99)
            print(f"  {stem}: cut {', '.join(todo)} ({size} px)", flush=True)
        views += [f"{stem}_{d}.jpg" for d in DIAG]
    return views


def build():
    views = cut()
    f = OUT / "predictions.json"
    preds = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
    if any(v not in preds for v in views):
        from ultralytics import YOLO
        m = YOLO(str(MODEL))
        for v in views:
            if v not in preds:
                preds[v] = [[c, round(s, 3), [round(x, 1) for x in b]] for c, s, b in T.detect(m, MODEL, OUT / "img" / v, LOW)]
        f.write_text(json.dumps(preds), encoding="utf-8")
    items = []
    for v in views:
        ps = [p for p in preds[v] if max(p[2][2] - p[2][0], p[2][3] - p[2][1]) >= MIN_PX]
        lab = [dict(box=b, cls=c) for c, s, b in ps if s >= SURE]
        sug = [dict(box=b, cls=c, conf=round(s, 2)) for c, s, b in ps if s < SURE]
        items.append(dict(view=v, split="train", date=DATE, labels="YOLO11n pre-labels", lab=lab, sug=sug))
    (OUT / "items.json").write_text(json.dumps(items), encoding="utf-8")
    page = (L.PAGE.replace("__ITEMS__", json.dumps(items))
            .replace('KEY="label_review_all_v1"', 'KEY="diag_review_v1"')
            .replace('a.download="label_review_answers.csv"', 'a.download="diag_review_answers.csv"')
            .replace("<title>Boll label review</title>", "<title>Diagonal views - boll labels</title>"))
    (OUT / "review.html").write_text(page, encoding="utf-8")
    n = Counter(); [n.update({"open" if x["cls"] == 0 else "closed": 1}) for it in items for x in it["lab"]]
    print(f"{len(items)} diagonal views: pre-labels open {n['open']}, closed {n['closed']}; "
          f"{sum(len(x['sug']) for x in items)} weaker suggestions")
    print(f"Open in your browser: {OUT / 'review.html'}")


def write():
    f = OUT / "answers.csv"
    dls = sorted((Path.home() / "Downloads").glob("diag_review_answers*.csv"), key=lambda x: x.stat().st_mtime)
    if dls and (not f.exists() or dls[-1].stat().st_mtime > f.stat().st_mtime):
        shutil.copy2(dls[-1], f)
    if not f.exists():
        sys.exit("No answers yet: press 'Download answers' on the page (Downloads/diag_review_answers.csv)")
    items = {x["view"]: x for x in json.loads((OUT / "items.json").read_text(encoding="utf-8"))}
    ans = defaultdict(lambda: dict(done=False, lab={}, sug={}, new=[]))
    for r in csv.DictReader(open(f, encoding="utf-8")):
        a = ans[r["view"]]
        if r["kind"] == "picture":
            a["done"] = r["new"] == "done"
        elif r["kind"] == "label":
            a["lab"][int(r["k"])] = r["new"]
        elif r["kind"] == "suggestion":
            a["sug"][int(r["k"])] = r["new"]
        elif r["kind"] == "new":
            a["new"].append((json.loads(r["box"]), r["new"]))
    stamp = f"{datetime.now():%Y%m%d_%H%M%S}"
    shutil.copytree(V / "train" / "labels", V / "train" / f"labels_before_diag_{stamp}")
    cnt = Counter()
    for view, x in items.items():
        a = ans[view]
        if not a["done"]:
            cnt["views not reviewed (left out)"] += 1
            continue
        keep, hidden = [], []
        for k, l in enumerate(x["lab"]):
            v = a["lab"].get(k, "clear")
            if v == "unclear":
                hidden.append(l["box"])
            elif v in ("open", "closed"):
                keep.append((0 if v == "open" else 1, l["box"]))
            else:
                keep.append((l["cls"], l["box"]))
        for k, s in enumerate(x["sug"]):
            v = a["sug"].get(k, "not_boll")
            if v in ("open", "closed"):
                keep.append((0 if v == "open" else 1, s["box"]))
            elif v == "unclear":
                hidden.append(s["box"])
        for b, v in a["new"]:
            if v in ("open", "closed"):
                keep.append((0 if v == "open" else 1, b))
            elif v == "unclear":
                hidden.append(b)
        ded = []                     # a suggestion confirmed on a boll that already has a box -> keep one box
        for c, b in keep:
            if any(L.E.iou(b, b2) >= 0.5 for _, b2 in ded):
                cnt["duplicate boxes dropped"] += 1
                continue
            ded.append((c, b))
        keep = ded
        im = Image.open(OUT / "img" / view).convert("RGB"); k = im.width / 1440
        d = ImageDraw.Draw(im)
        for b in hidden:
            d.rectangle(((b[0] - 2) * k, (b[1] - 2) * k, (b[2] + 2) * k, (b[3] + 2) * k), fill=(114, 114, 114))
        im.save(V / "train" / "images" / view, quality=95)
        (V / "train" / "labels" / f"{Path(view).stem}.txt").write_text("".join(L.yolo(c, b) + "\n" for c, b in keep),
                                                                         encoding="utf-8")
        cnt["views added to train"] += 1; cnt["hidden (grey)"] += len(hidden)
        for c, _ in keep:
            cnt["open bolls" if c == 0 else "closed bolls"] += 1
    print(dict(cnt), f"| label backup: data_native/train/labels_before_diag_{stamp}")


if __name__ == "__main__":
    write() if sys.argv[1:] == ["write"] else build()
