"""
4-VIEW CHECK of the ACTIVE boll detector on every photo of the 4-POV folder (agrieye_output/povs/<station>/<date>/).
No training. One sheet per photo (N E / S W) with your boxes and the model's, plus a summary per photo.

  python check_pov4.py                 # all photos
  python check_pov4.py --date 2026-08-20

Answer key = cleaned labels (data_clean, your review of all 140 pictures); hidden/unclear bolls are ignored.
Model = agrieye_output/boll_detector/boll_det (tile80), run on 2x2 tiles, cut-off 0.25, bolls >= 24 px.
Each photo is marked by its split: TEST / VALID = the model never trained on it (fair); TRAIN = it learned from it
(score is flattering, shown only so you can look at the pictures).
Output: sample_results/pov4_check/<split>_<station>_<date>_<time>_4pov.jpg + summary.txt / summary.csv
"""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

import eval_roboflow_detect as E
import train_visit as T

ROOT = T.ROOT
POVS = ROOT / "agrieye_output" / "povs"
CLEAN = T.HOME / "data_clean"
ORIG = T.HOME / "data_photo_split"                       # original pictures (train/valid in data_clean are greyed)
MODEL = T.HOME / "boll_det" / "weights" / "best.pt"
OUT = ROOT / "sample_results" / "pov4_check"
CUT, MIN_PX, S = 0.25, 24, 1200


def font(n):
    try:
        return ImageFont.truetype("arial.ttf", n)
    except Exception:
        return None


def hidden_boxes():
    h = defaultdict(list)
    for r in csv.DictReader(open(CLEAN / "review_log.csv", encoding="utf-8")):
        if r["answer"] == "unclear":
            h[Path(r["view"]).stem].append(tuple(json.loads(r["box"])))
    return h


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--date"); a = ap.parse_args()
    split = {Path(r["view"]).stem: r["split"] for r in csv.DictReader(open(CLEAN / "split.csv", encoding="utf-8"))}
    hid = hidden_boxes()
    photos = defaultdict(dict)                           # station_date_time -> {N: path, ...}
    for f in sorted(POVS.glob("*/*/*.jpg")):
        st, date = f.parent.parent.name, f.parent.name
        if a.date and date != a.date:
            continue
        t, d = f.stem.rsplit("_", 1)
        photos[f"{st}_{date}_{t}"][d] = f
    from ultralytics import YOLO
    m = YOLO(str(MODEL))
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for photo, views in photos.items():
        sp = next((split[f"{photo}_{d}"] for d in "NESW" if f"{photo}_{d}" in split), "unlabelled")
        sheet = Image.new("RGB", (2 * S, 2 * S + 60), "white")
        tot = dict(bolls=0, found=0, extra=0, open=0, open_found=0)
        for i, d in enumerate("NESW"):
            if d not in views:
                continue
            stem = f"{photo}_{d}"
            im = Image.open(views[d]).convert("RGB"); dr = ImageDraw.Draw(im)
            p = [(c, s, b) for c, s, b in T.detect(m, MODEL, views[d], CUT) if max(b[2] - b[0], b[3] - b[1]) >= MIN_PX]
            sub = split.get(stem)
            lab = CLEAN / sub / "labels" / f"{stem}.txt" if sub else None
            g = [x for x in (E.ground_truth(lab, 1440, 1440) if lab and lab.exists() else [])
                 if max(x[1][2] - x[1][0], x[1][3] - x[1][1]) >= MIN_PX]
            ig = list(hid.get(stem, []))
            used, found, ofound = set(), 0, 0
            for gc, gb in g:
                best = max(((E.iou(gb, b), j) for j, (c, s, b) in enumerate(p) if j not in used), default=(0, -1))
                ok = best[0] >= 0.5
                if ok:
                    used.add(best[1]); found += 1; ofound += gc == 0
                dr.rectangle(gb, outline=(255, 230, 0) if ok else (255, 40, 40), width=3)
            extra = sum(1 for j, (c, s, b) in enumerate(p) if j not in used and not any(E.iou(b, x) >= 0.3 for x in ig))
            for c, s, b in p:
                dr.rectangle(b, outline=(255, 79, 216) if c == 0 else (47, 208, 255), width=2)
            for b in ig:
                dr.rectangle(b, outline=(150, 150, 150), width=2)
            n_open = sum(gc == 0 for gc, _ in g)
            dr.rectangle((0, 0, 1440, 46), fill=(0, 0, 0))
            dr.text((10, 8), f"{d}:  bolls {len(g)} (open {n_open})   found {found} ({100 * found / max(len(g), 1):.0f}%)   "
                             f"missed {len(g) - found}   extra boxes {extra}", fill="white", font=font(28))
            for k, v in (("bolls", len(g)), ("found", found), ("extra", extra), ("open", n_open), ("open_found", ofound)):
                tot[k] += v
            sheet.paste(im.resize((S, S)), ((i % 2) * S, (i // 2) * S + 60))
        dr = ImageDraw.Draw(sheet)
        fair = sp in ("test", "valid")
        dr.text((10, 6), f"{photo}   [{sp.upper()}{'' if fair else ' - model trained on it, score flattering'}]   "
                         f"bolls {tot['bolls']}, found {tot['found']} ({100 * tot['found'] / max(tot['bolls'], 1):.0f}%), "
                         f"open found {tot['open_found']}/{tot['open']}, extra boxes {tot['extra']}", fill="black", font=font(28))
        dr.text((10, 38), "yellow = your boll, found   red = your boll, MISSED   pink = model open   cyan = model closed   "
                          f"grey = hidden (ignored)   cut-off {CUT}, bolls >= {MIN_PX} px", fill=(80, 80, 80), font=font(18))
        f = OUT / f"{sp}_{photo}_4pov.jpg"; sheet.save(f, quality=90)
        rows.append(dict(photo=photo, split=sp, **tot))
        print(f"  {sp:<6} {photo}: found {tot['found']}/{tot['bolls']}  open {tot['open_found']}/{tot['open']}  extra {tot['extra']}", flush=True)
    with open(OUT / "summary.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    L = [f"4-view check: active boll detector (tile80), cut-off {CUT}, bolls >= {MIN_PX} px, cleaned labels", "",
         f"{'group':<26}{'photos':>7}{'bolls':>7}{'found':>7}{'%':>7}{'open':>6}{'open found':>11}{'extra':>7}"]
    groups = [("FAIR (test + valid)", lambda r: r["split"] in ("test", "valid")),
              ("train (seen, flattering)", lambda r: r["split"] == "train")]
    groups += [(f"  fair, {d}", (lambda d: lambda r: r["split"] in ("test", "valid") and r["photo"].split("_")[1] == d)(d))
               for d in sorted({r["photo"].split("_")[1] for r in rows})]
    for name, fn in groups:
        rs = [r for r in rows if fn(r)]
        if not rs:
            continue
        b = sum(r["bolls"] for r in rs); fo = sum(r["found"] for r in rs); o = sum(r["open"] for r in rs)
        of = sum(r["open_found"] for r in rs); ex = sum(r["extra"] for r in rs)
        L.append(f"{name:<26}{len(rs):>7}{b:>7}{fo:>7}{100 * fo / max(b, 1):>6.0f}%{o:>6}{f'{of} ({100 * of / max(o, 1):.0f}%)':>11}{ex:>7}")
    L += ["", "found = your boll has a model box overlapping >= 0.5 (either class); extra = model box on no boll of yours",
          "(some extra boxes are real bolls nobody labelled). Sheets: " + str(OUT)]
    (OUT / "summary.txt").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
