"""
SAM 3 leaf segmentation - CLEAN copy with every different picture only once.

The camera saved the same frames again under new file names / timestamps, so the 1,752 views of
pov_all_labels/leaves_dataset hold only ~156 different pictures. This keeps ONE copy of each
(same picture = identical bytes (md5) OR 24x24 grey thumbnails differing < 1/255 on average) with its
SAM 3 leaf outlines + healthy / diseased label, and recounts. No SAM 3 run, no training.

  python make_leaves_unique.py
Output: agrieye_output/pov_all_labels/leaves_dataset_unique/
        images/ labels/ (YOLO segmentation: class x1 y1 x2 y2 ... normalised)  data.yaml  views.csv
        previews/<date>/  gallery.html  summary.txt
"""
import csv
import hashlib
import shutil
from collections import Counter, defaultdict

import numpy as np
from PIL import Image

import export_pov_all_labels as X

SRC = X.LAB / "leaves_dataset"
DST = X.LAB / "leaves_dataset_unique"


def thumb(p):
    return np.asarray(Image.open(p).convert("L").resize((24, 24), Image.BILINEAR), np.float32)


def main():
    rows = list(csv.DictReader(open(SRC / "views.csv", encoding="utf-8")))
    rows.sort(key=lambda r: (r["date"], r["file"], r["direction"]))
    groups = defaultdict(list)                             # md5 -> views
    for r in rows:
        groups[hashlib.md5((SRC / "images" / r["view"]).read_bytes()).hexdigest()].append(r)
    keep, thumbs = [], []                                  # merge near-identical md5 groups by thumbnail
    for g in groups.values():
        t = thumb(SRC / "images" / g[0]["view"])
        for k, t2 in enumerate(thumbs):
            if np.abs(t - t2).mean() < 1:
                keep[k] += g; break
        else:
            keep.append(list(g)); thumbs.append(t)
    if DST.exists():
        shutil.rmtree(DST)
    X.prepare(DST, X.LEAF_NAMES)
    vrows, grows, per = [], [], defaultdict(Counter)
    for g in keep:
        r = g[0]                                           # first (date, file) of the group
        stem = r["view"][:-4]
        X.link(SRC / "images" / r["view"], DST / "images" / r["view"])
        shutil.copy2(SRC / "labels" / f"{stem}.txt", DST / "labels" / f"{stem}.txt")
        pv = SRC / "previews" / r["date"] / r["view"]
        if pv.exists():
            (DST / "previews" / r["date"]).mkdir(parents=True, exist_ok=True)
            shutil.copy2(pv, DST / "previews" / r["date"] / r["view"])
        h, d, s = int(r["healthy"]), int(r["diseased"]), int(r["small"])
        per[r["date"]].update({0: h, 1: d, 2: s, "views": 1})
        vrows.append(dict(view=r["view"], file=r["file"], date=r["date"], direction=r["direction"],
                          healthy=h, diseased=d, small=s, copies=len(g) - 1,
                          same_picture_as=";".join(x["view"] for x in g[1:])))
        grows.append(dict(date=r["date"], name=stem, text=f"healthy {h}, diseased {d}, small {s}"
                                                          + (f"  ({len(g) - 1} copies dropped)" if len(g) > 1 else "")))
    X.views_csv(DST, vrows)
    X.gallery(DST, "AgriEYE 360 - SAM 3 leaf segmentation, every different picture once", grows,
              "green = healthy leaf, red = diseased leaf, grey = leaf too small to judge (&lt; 40 px)")
    T = Counter()
    lines = ["SAM 3 LEAF SEGMENTATION - every different picture once (copies removed)",
             f"{len(rows)} views in leaves_dataset -> {len(keep)} different pictures "
             f"({len(rows) - len(keep)} repeated copies dropped)", "",
             f"{'date':<12}{'pictures':>9}{'healthy':>9}{'diseased':>10}{'small':>8}{'% diseased':>12}"]
    for dt, c in sorted(per.items()):
        T.update(c)
        lines.append(f"{dt:<12}{c['views']:>9}{c[0]:>9}{c[1]:>10}{c[2]:>8}{100 * c[1] / max(c[0] + c[1], 1):>11.1f}%")
    lines.append(f"{'TOTAL':<12}{T['views']:>9}{T[0]:>9}{T[1]:>10}{T[2]:>8}{100 * T[1] / max(T[0] + T[1], 1):>11.1f}%")
    lines += ["", "Outlines: SAM 3 (prompt 'leaf'); healthy / diseased: disease classifier v2 (89.2 %); small = < 40 px, not judged.",
              "% diseased = diseased / (healthy + diseased). Views are the old 1440 px slices.",
              "Before training: split by 360 photo (the 4 directions of one photo, and shots of the same plant on the",
              "same visit, must stay in the same split) - 'file' and 'date' columns in views.csv."]
    (DST / "summary.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines) + f"\n\nFiles: {DST}")


if __name__ == "__main__":
    main()
