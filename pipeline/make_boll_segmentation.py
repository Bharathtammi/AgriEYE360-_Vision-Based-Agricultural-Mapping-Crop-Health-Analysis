"""
SAM 3 segmentation of COTTON BOLLS: an outline (mask) for every hand-checked boll box. No training.

Input : the 140 full-size views (agrieye_output/pov_native/views, 35 photos x N/E/S/W, every picture once)
        + the hand-checked boll boxes of data_native (open / closed; split A train / valid / test).
SAM 3 gets each boll BOX as the prompt and returns the boll's outline. Views are cut into the same 3 x 3 tiles
(40 % of the view) as the detector, so small bolls stay big enough; a boll that fits no tile gets its own window.
Hidden / unclear bolls are not outlined: listed as boxes in <split>/hidden/.

  python make_boll_segmentation.py              # all 140 views (resumes: finished views are skipped)
  python make_boll_segmentation.py --limit 1    # quick check on one view
  python make_boll_segmentation.py --redo       # start again
Output: agrieye_output/boll_segmentation/
        <split>/images  <split>/labels (YOLO segmentation: class x1 y1 x2 y2 ... ; 0 open_boll, 1 closed_boll)
        <split>/hidden  data.yaml  views.csv  previews/<date>/  gallery.html  summary.txt
"""
import argparse
import csv
import shutil
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

import eval_roboflow_detect as E
import export_pov_all_labels as X
import train_visit as T

ROOT = Path(__file__).resolve().parent
VIEWS = ROOT / "agrieye_output" / "pov_native" / "views"
SRC = T.HOME / "data_native"
DST = ROOT / "agrieye_output" / "boll_segmentation"
NAMES = ["open_boll", "closed_boll"]
COL = [(255, 230, 0), (0, 220, 255)]                 # open yellow, closed cyan (same as the check sheets)


def predictor():
    from ultralytics.models.sam import SAM3Predictor
    return SAM3Predictor(overrides=dict(task="segment", mode="predict", model=str(ROOT / "sam3.pt"), device="cpu",
                                        imgsz=644, save=False, verbose=False))


def segment(pred, im, boxes):
    """boxes [(cls, (x1,y1,x2,y2))] in view pixels -> [(cls, box, polygon or None)]"""
    W = im.size[0]; Tz, S = T.grid_tiles(W, 3)
    tiles = [(tx, ty) for ty in S for tx in S]
    jobs = defaultdict(list)
    for i, (c, b) in enumerate(boxes):
        inside = [(min(b[0] - tx, b[1] - ty, tx + Tz - b[2], ty + Tz - b[3]), (tx, ty)) for tx, ty in tiles]
        m, t = max(inside)
        if m < 2:                                       # fits no tile: own window centred on the boll
            t = (int(min(max((b[0] + b[2]) / 2 - Tz / 2, 0), W - Tz)), int(min(max((b[1] + b[3]) / 2 - Tz / 2, 0), W - Tz)))
            t = t if min(b[0] - t[0], b[1] - t[1], t[0] + Tz - b[2], t[1] + Tz - b[3]) >= 0 else ("box", i)
        jobs[t].append(i)
    out = [None] * len(boxes)
    for t, idx in jobs.items():
        if t[0] == "box":                               # bigger than a tile (rare): window = the box + margin
            b = boxes[idx[0]][1]; s = max(b[2] - b[0], b[3] - b[1]) * 1.3
            x0, y0 = int(max(0, (b[0] + b[2] - s) / 2)), int(max(0, (b[1] + b[3] - s) / 2))
            win = (x0, y0, int(min(W, x0 + s)), int(min(W, y0 + s)))
        else:
            win = (t[0], t[1], t[0] + Tz, t[1] + Tz)
        crop = np.ascontiguousarray(np.asarray(im.crop(win))[:, :, ::-1])
        pred.set_image(crop)
        bb = [[boxes[i][1][0] - win[0], boxes[i][1][1] - win[1], boxes[i][1][2] - win[0], boxes[i][1][3] - win[1]] for i in idx]
        res = pred(bboxes=bb)
        res = res[0] if isinstance(res, (list, tuple)) else res
        polys = res.masks.xy if res.masks is not None else [[]] * len(idx)
        for i, p in zip(idx, polys):
            p = np.asarray(p, dtype=float)
            out[i] = p + [win[0], win[1]] if len(p) >= 3 else None
    return [(c, b, p) for (c, b), p in zip(boxes, out)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--redo", action="store_true")
    a = ap.parse_args()
    if a.redo and DST.exists():
        shutil.rmtree(DST)
    rows = list(csv.DictReader(open(SRC / "split.csv", encoding="utf-8")))
    for sp in ("train", "valid", "test"):
        for sub in ("images", "labels", "hidden"):
            (DST / sp / sub).mkdir(parents=True, exist_ok=True)
    (DST / "data.yaml").write_text(f"path: {DST.as_posix()}\ntrain: train/images\nval: valid/images\ntest: test/images\n"
                                   f"nc: 2\nnames: {NAMES}\n", encoding="utf-8")
    hidden_src = {}                                     # hidden boxes: test has ignore/, train/valid need the review log
    import json
    man = {r["view"]: r for r in csv.DictReader(open(ROOT / "agrieye_output" / "pov_native" / "manifest.csv", encoding="utf-8"))}
    for r in csv.DictReader(open(T.HOME / "data_clean" / "review_log.csv", encoding="utf-8")):
        if r["answer"] == "unclear":
            k = float(man[r["view"]]["scale"])
            hidden_src.setdefault(r["view"], []).append([x * k for x in json.loads(r["box"])])
    pred = None; todo = rows[:a.limit] if a.limit else rows; t0 = time.time(); done = 0
    for n, r in enumerate(todo, 1):
        v, sp = r["view"], r["split"]; stem = v[:-4]
        lab = DST / sp / "labels" / f"{stem}.txt"
        if lab.exists():
            continue
        pred = pred or predictor()
        im = Image.open(VIEWS / v).convert("RGB"); W = im.size[0]
        boxes = [(c, b) for c, b in E.ground_truth(SRC / sp / "labels" / f"{stem}.txt", W, W)]
        segs = segment(pred, im, boxes) if boxes else []
        lines = []
        for c, b, p in segs:
            if p is None:                               # SAM 3 gave no outline: keep the box as a 4-corner outline
                p = np.array([[b[0], b[1]], [b[2], b[1]], [b[2], b[3]], [b[0], b[3]]])
            lines.append(f"{c} " + " ".join(f"{min(max(x / W, 0), 1):.5f} {min(max(y / W, 0), 1):.5f}" for x, y in p))
        X.link(VIEWS / v, DST / sp / "images" / v)
        hid = hidden_src.get(v, [])
        (DST / sp / "hidden" / f"{stem}.txt").write_text("".join(
            f"{(b[0] + b[2]) / 2 / W:.5f} {(b[1] + b[3]) / 2 / W:.5f} {(b[2] - b[0]) / W:.5f} {(b[3] - b[1]) / W:.5f}\n" for b in hid),
            encoding="utf-8")
        pv = DST / "previews" / r["date"] / f"{stem}.jpg"; pv.parent.mkdir(parents=True, exist_ok=True)
        dr = ImageDraw.Draw(im, "RGBA"); lw = max(2, W // 700)
        for b in hid:
            dr.rectangle(b, outline=(150, 150, 150, 255), width=lw)
        for c, b, p in segs:
            if p is None:
                dr.rectangle(b, outline=(255, 40, 40, 255), width=lw)
            else:
                dr.polygon([tuple(q) for q in p], fill=COL[c] + (90,), outline=COL[c] + (255,), width=lw)
        im.thumbnail((1000, 1000)); im.save(pv, quality=85)
        lab.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")   # last: marks the view done
        (DST / sp / "labels" / f"{stem}.nomask").write_text(str(sum(p is None for _, _, p in segs)))
        done += 1
        print(f"  {n}/{len(todo)} {v}: {len(segs)} bolls, {sum(p is None for _, _, p in segs)} without outline "
              f"({(time.time() - t0) / done:.0f} s/view)", flush=True)
    report(rows)


def report(rows):
    vrows, grows, per = [], [], defaultdict(Counter)
    for r in rows:
        sp, stem = r["split"], r["view"][:-4]
        lab = DST / sp / "labels" / f"{stem}.txt"
        if not lab.exists():
            continue
        cls = [l[0] for l in lab.read_text().splitlines() if l.strip()]
        nm = int((DST / sp / "labels" / f"{stem}.nomask").read_text() or 0)
        hid = len([l for l in (DST / sp / "hidden" / f"{stem}.txt").read_text().splitlines() if l.strip()])
        o, c = cls.count("0"), cls.count("1")
        per[sp].update(views=1, open=o, closed=c, nomask=nm, hidden=hid); per["ALL"].update(views=1, open=o, closed=c, nomask=nm, hidden=hid)
        vrows.append(dict(view=r["view"], split=sp, date=r["date"], px=r["px"], open=o, closed=c, no_outline=nm, hidden=hid))
        grows.append(dict(date=r["date"], name=stem, text=f"{sp}: open {o}, closed {c}" + (f", {nm} box only" if nm else "")))
    if not vrows:
        return
    X.views_csv(DST, vrows)
    X.gallery(DST, "AgriEYE 360 - SAM 3 cotton boll segmentation (hand-checked boxes as prompts)", grows,
              "yellow = open boll, cyan = closed boll, red box = SAM 3 gave no outline (box kept), grey box = hidden / unclear (not outlined)")
    L = ["SAM 3 COTTON BOLL SEGMENTATION - outline for every hand-checked boll (box = SAM 3 prompt)",
         "140 full-size views = 35 photos x N/E/S/W, every picture once; split A (by photo) as the boll detector.", "",
         f"{'split':<7}{'views':>6}{'open':>7}{'closed':>8}{'no outline':>12}{'hidden':>8}"]
    for sp in ("train", "valid", "test", "ALL"):
        c = per[sp]
        L.append(f"{sp:<7}{c['views']:>6}{c['open']:>7}{c['closed']:>8}{c['nomask']:>12}{c['hidden']:>8}")
    L += ["", "no outline = SAM 3 returned nothing for that box -> the box is written as a 4-corner outline.",
          "hidden = hidden / unclear bolls (marked in the label review): NOT outlined, boxes in <split>/hidden/."]
    (DST / "summary.txt").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L) + f"\n\nFiles: {DST}")


if __name__ == "__main__":
    main()
