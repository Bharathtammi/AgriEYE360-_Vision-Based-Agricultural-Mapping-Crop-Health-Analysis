"""
STAGE 1 rebuild: slice the 140 different pictures again at FULL size (no detail thrown away, no shrinking - so no jagged edges), JPEG q99.

  python slice_native.py

Which pictures: exactly the 140 views of the clean photo split (data_photo_split/split.csv), same file names,
so every label / review answer maps 1:1. Each view is cut from its own 360 photo (found by its time stamp).
Size: native = panorama width / pi  (1833 px for 5760-wide photos, 3810 px for the 12K photos of 21-22 Jul, 20 Aug)
      - the old views were a fixed 1440 px (wrong "quarter of the width" rule, no anti-aliasing).
Same projection, 90 deg field of view, level, compass-aligned (N E S W) as before.
Check: each new view, shrunk to 1440, is compared with the old view (mean pixel difference; small = same picture).
Output: agrieye_output/pov_native/views/<view>.jpg  +  manifest.csv (view, source, panorama size, px, scale, check)
Old views are not touched. No training.
"""
import csv
import math
from pathlib import Path

import cv2
import numpy as np

import agrieye as A

ROOT = Path(__file__).resolve().parent
SPLIT = ROOT / "agrieye_output" / "boll_detector" / "data_photo_split"
SRC = ROOT / "AgriEye 360 field data" / "Data set" / "overall dataset"
CAT = ROOT / "agrieye_output" / "pov_all" / "catalog.csv"
OUT = ROOT / "agrieye_output" / "pov_native"
DIRS = {"N": 0, "E": 90, "S": 180, "W": 270}
FOV, PITCH, Q = 90, 0, 99


def source_of(view, by_time):
    stem = Path(view).stem.rsplit("_", 1)[0]               # P03_2026-07-31_20260731_080244 | image_20260721_181742
    if stem.startswith("image_"):
        return SRC / f"{stem}.jpg"
    t = stem[-15:]                                          # 20260731_080244 (EXIF time = photo id)
    return SRC / by_time[t]


def main():
    A.Image.MAX_IMAGE_PIXELS = None
    rows = list(csv.DictReader(open(SPLIT / "split.csv", encoding="utf-8")))
    by_time = {}
    for c in csv.DictReader(open(CAT, encoding="utf-8")):
        if c["date"] != "unknown" and c["time"]:
            t = c["date"].replace("-", "") + "_" + c["time"].replace(":", "")
            if t not in by_time or not c["duplicate_of"]:
                by_time[t] = c["file"]
    (OUT / "views").mkdir(parents=True, exist_ok=True)
    cache, man = {}, []
    for k, r in enumerate(sorted(rows, key=lambda r: r["view"]), 1):
        view = r["view"]; d = Path(view).stem.rsplit("_", 1)[1]
        src = source_of(view, by_time)
        out = OUT / "views" / view
        w, h = A.Image.open(src).size
        size = int(round(w / math.pi))
        if out.exists():                                    # resume: already sliced
            v = A.imread(out)
        else:
            if src not in cache:
                cache.clear()                               # one 12K photo at a time (memory)
                m = A.read_meta(src); img = A.imread(src)
                cache[src] = (img, float(m["heading"]) if m["heading"] is not None else 0.0)
            img, heading = cache[src]
            yaw = ((DIRS[d] - heading + 180) % 360) - 180
            v = A.equirect_to_perspective(img, FOV, yaw, PITCH, size)
            tmp = out.with_suffix(".tmp.jpg")
            A.imwrite(tmp, v, Q); tmp.replace(out)          # never leave a half-written view
        old = A.imread(SPLIT / r["split"] / "images" / view)
        diff = float(np.abs(cv2.resize(v, (1440, 1440), interpolation=cv2.INTER_AREA).astype(int) - old.astype(int)).mean())
        man.append(dict(view=view, split=r["split"], source=src.name, panorama=f"{w}x{h}", px=size,
                        scale=round(size / 1440, 4), MB=round(out.stat().st_size / 2**20, 2), diff_to_old=round(diff, 2)))
        print(f"  {k:>3}/{len(rows)} {view}  {size} px  {man[-1]['MB']} MB  diff to old {diff:.1f}", flush=True)
    with open(OUT / "manifest.csv", "w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(man[0])); wr.writeheader(); wr.writerows(man)
    from collections import Counter
    c = Counter((m["px"], m["panorama"]) for m in man)
    print(f"\n{len(man)} views -> {OUT / 'views'}")
    for (px, pano), n in sorted(c.items()):
        mb = [m["MB"] for m in man if m["px"] == px]
        print(f"  {n:>3} views {px} px from {pano} panoramas, {np.mean(mb):.1f} MB each (min {min(mb)}, max {max(mb)})")
    bad = [m for m in man if m["diff_to_old"] > 8]
    print(f"  alignment check: mean difference to old views {np.mean([m['diff_to_old'] for m in man]):.1f} "
          f"(max {max(m['diff_to_old'] for m in man):.1f}); views that look different: {len(bad)}")
    for m in bad:
        print(f"    CHECK {m['view']}  diff {m['diff_to_old']}")


if __name__ == "__main__":
    main()
