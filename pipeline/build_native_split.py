"""
STAGE 3+4 rebuild: full-size views (pov_native) + your cleaned labels + the 70/20/10 split by PHOTO (option A).

  python build_native_split.py          # build data_native + check sheets
No training.

Labels: data_clean labels (your review of all 140 pictures). YOLO boxes are fractions of the picture, so they are
the same on the bigger views. Hidden/unclear bolls (review_log.csv, pixels of the old 1440 px view) are scaled by
the view's factor (1.2729 or 2.6458): painted grey + unlabelled in train/valid, IGNORE zones in test (picture untouched).
Split A: 35 photos -> train 24 / valid 7 / test 4 (= 96 / 28 / 16 pictures). All views of a photo (and its copies /
near-twins - the 'group' of split.csv) stay together. Chosen so that
  test  = one photo from each of 20 Aug, 31 Jul, 4 Aug, 6 Aug (open AND closed bolls), ~10 % of both
  valid = every visit at least once, ~20 % of both open and closed bolls.
Output: agrieye_output/boll_detector/data_native/{train,valid,test}/{images,labels}, test/ignore, data.yaml,
        split.csv, summary.txt, check/<photo>.jpg (4 views with the boxes, to check they sit on the bolls)
"""
import csv
import itertools
import json
import random
import shutil
from collections import defaultdict
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent
HOME = ROOT / "agrieye_output" / "boll_detector"
CLEAN = HOME / "data_clean"
NATIVE = ROOT / "agrieye_output" / "pov_native"
DST = HOME / "data_native"
GREY = (114, 114, 114)


def counts(lab):
    o = c = 0
    for l in lab.read_text().splitlines():
        if l.strip():
            o += l[0] == "0"; c += l[0] == "1"
    return o, c


def main():
    rows = list(csv.DictReader(open(CLEAN / "split.csv", encoding="utf-8")))
    man = {r["view"]: r for r in csv.DictReader(open(NATIVE / "manifest.csv", encoding="utf-8"))}
    hidden = defaultdict(list)
    for r in csv.DictReader(open(CLEAN / "review_log.csv", encoding="utf-8")):
        if r["answer"] == "unclear":
            hidden[r["view"]].append(json.loads(r["box"]))
    groups = defaultdict(list)
    for r in rows:
        r["lab"] = CLEAN / r["split"] / "labels" / f"{Path(r['view']).stem}.txt"
        groups[r["group"]].append(r)
    gdate = {g: rs[0]["date"] for g, rs in groups.items()}
    oc = {g: tuple(map(sum, zip(*[counts(r["lab"]) for r in rs]))) for g, rs in groups.items()}
    O, C = sum(v[0] for v in oc.values()), sum(v[1] for v in oc.values())
    share = lambda gs: (sum(oc[g][0] for g in gs) / O, sum(oc[g][1] for g in gs) / C)
    by_date = defaultdict(list)
    for g, d in gdate.items():
        by_date[d].append(g)
    # test: one photo of each of 4 visits, ~10 % of open and closed
    best = None
    for t in itertools.product(*[by_date[d] for d in ("20260820", "20260731", "20260804", "20260806")]):
        so, sc = share(t); cost = abs(so - .10) + abs(sc - .10)
        if best is None or cost < best[0]:
            best = (cost, set(t))
    test = best[1]
    # valid: 7 photos, every visit once + 1, ~20 % of open and closed (random search, fixed seed)
    rest = [g for g in groups if g not in test]
    random.seed(0); best = None
    for _ in range(200000):
        v = {random.choice([g for g in by_date[d] if g in rest]) for d in sorted(by_date)}
        while len(v) < 7:
            v.add(random.choice(rest))
        so, sc = share(v); cost = abs(so - .20) + abs(sc - .20)
        if best is None or cost < best[0]:
            best = (cost, frozenset(v))
    valid = set(best[1])
    split = {g: "test" if g in test else "valid" if g in valid else "train" for g in groups}
    if DST.exists():
        shutil.rmtree(DST)                                  # only this script writes here
    out_rows = []
    for g, rs in groups.items():
        sp = split[g]
        for sub in ("images", "labels") + (("ignore",) if sp == "test" else ()):
            (DST / sp / sub).mkdir(parents=True, exist_ok=True)
        for r in rs:
            v = r["view"]; stem = Path(v).stem; k = float(man[v]["scale"])
            hid = [[x * k for x in b] for b in hidden.get(v, [])]
            shutil.copy2(r["lab"], DST / sp / "labels" / f"{stem}.txt")
            if sp == "test":
                shutil.copy2(NATIVE / "views" / v, DST / sp / "images" / v)
                W = int(man[v]["px"])
                (DST / sp / "ignore" / f"{stem}.txt").write_text("".join(
                    f"1 {(b[0] + b[2]) / 2 / W:.5f} {(b[1] + b[3]) / 2 / W:.5f} {(b[2] - b[0]) / W:.5f} {(b[3] - b[1]) / W:.5f}\n"
                    for b in hid), encoding="utf-8")
            else:
                im = Image.open(NATIVE / "views" / v).convert("RGB"); d = ImageDraw.Draw(im); m = 2 * k
                for b in hid:
                    d.rectangle((b[0] - m, b[1] - m, b[2] + m, b[3] + m), fill=GREY)
                im.save(DST / sp / "images" / v, quality=99)
            o, c = counts(r["lab"])
            out_rows.append(dict(view=v, date=r["date"], group=g, split=sp, old_split=r["split"], px=man[v]["px"],
                                 open=o, closed=c, hidden=len(hid)))
    NL = chr(10)
    (DST / "data.yaml").write_text(f"path: {DST.as_posix()}{NL}train: train/images{NL}val: valid/images{NL}test: test/images{NL}"
                                   f"nc: 2{NL}names: ['open_boll', 'closed_boll']{NL}", encoding="utf-8")
    with open(DST / "split.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out_rows[0])); w.writeheader(); w.writerows(out_rows)
    L = ["data_native: full-size views + cleaned labels, split A (70/20/10 by photo)", "",
         f"{'split':<7}{'photos':>7}{'pictures':>9}{'open':>7}{'closed':>8}{'hidden':>8}   visits"]
    for sp in ("train", "valid", "test"):
        rs = [r for r in out_rows if r["split"] == sp]
        gs = {r["group"] for r in rs}
        L.append(f"{sp:<7}{len(gs):>7}{len(rs):>9}{sum(r['open'] for r in rs):>7}{sum(r['closed'] for r in rs):>8}"
                 f"{sum(r['hidden'] for r in rs):>8}   " + ", ".join(sorted({r['date'][4:6] + '-' + r['date'][6:] for r in rs})))
    L += ["", "test photos: " + ", ".join(sorted({r['view'].rsplit('_', 1)[0] for r in out_rows if r['split'] == 'test'})),
          "valid photos: " + ", ".join(sorted({r['view'].rsplit('_', 1)[0] for r in out_rows if r['split'] == 'valid'})),
          "hidden = hidden/unclear bolls: grey in train/valid pictures, ignore zones in test."]
    (DST / "summary.txt").write_text(NL.join(L), encoding="utf-8")
    print(NL.join(L))
    sheets(out_rows)


def sheets(out_rows):
    """4 views per photo with the boxes drawn on the NEW pictures (yellow open, cyan closed, grey hidden)."""
    (DST / "check").mkdir(exist_ok=True)
    photos = defaultdict(list)
    for r in out_rows:
        photos[(r["split"], r["view"].rsplit("_", 1)[0])].append(r)
    S = 1000
    for (sp, ph), rs in photos.items():
        sheet = Image.new("RGB", (2 * S, 2 * S + 40), "white"); dr0 = ImageDraw.Draw(sheet)
        for i, r in enumerate(sorted(rs, key=lambda r: "NESW".index(r["view"][-5]))):
            v = r["view"]; im = Image.open(DST / sp / "images" / v).convert("RGB"); W = im.size[0]; d = ImageDraw.Draw(im)
            lw = max(2, W // 500)
            for l in (DST / sp / "labels" / f"{Path(v).stem}.txt").read_text().splitlines():
                if l.strip():
                    c, x, y, w, h = map(float, l.split())
                    d.rectangle(((x - w / 2) * W, (y - h / 2) * W, (x + w / 2) * W, (y + h / 2) * W),
                                outline=(255, 230, 0) if c == 0 else (47, 208, 255), width=lw)
            ig = DST / sp / "ignore" / f"{Path(v).stem}.txt"
            if ig.exists():
                for l in ig.read_text().splitlines():
                    c, x, y, w, h = map(float, l.split())
                    d.rectangle(((x - w / 2) * W, (y - h / 2) * W, (x + w / 2) * W, (y + h / 2) * W), outline=(160, 160, 160), width=lw)
            sheet.paste(im.resize((S, S)), ((i % 2) * S, (i // 2) * S + 40))
        dr0.text((10, 12), f"{sp.upper()}  {ph}   ({rs[0]['px']} px views)   yellow = open, cyan = closed, grey = hidden "
                           "(grey patch in train/valid, outline in test)", fill="black")
        sheet.save(DST / "check" / f"{sp}_{ph}.jpg", quality=88)
    print(f"Check sheets: {DST / 'check'}  ({len(photos)} photos)")


if __name__ == "__main__":
    main()
