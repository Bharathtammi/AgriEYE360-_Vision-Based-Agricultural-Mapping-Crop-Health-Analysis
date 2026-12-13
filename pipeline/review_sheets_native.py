"""
Review sheets: one model (default y26 = YOLO26n on full-size views) on the TEST photos of data_native (never trained on).
One sheet per photo (N E / S W): your boxes found (yellow) / missed (red), model open (pink) / closed (cyan), hidden (grey).
No training.

  python review_sheets_native.py            # y26
  python review_sheets_native.py y11        # another run of data_native/runs
Output: sample_results/review_<run>/<photo>_4pov.jpg
"""
import sys
from collections import defaultdict
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

import eval_roboflow_detect as E
import train_visit as T

RUN = sys.argv[1] if len(sys.argv) > 1 else "y26"
V = T.HOME / "data_native"
W8 = V / "runs" / RUN / "weights" / "best.pt"
OUT = T.ROOT / "sample_results" / f"review_{RUN}"
CUT, MIN_PX, S = 0.25, 24, 1200


def font(n):
    try:
        return ImageFont.truetype("arial.ttf", n)
    except Exception:
        return None


def main():
    from ultralytics import YOLO
    m = YOLO(str(W8))
    OUT.mkdir(parents=True, exist_ok=True)
    g = T.gts(V / "test" / "images")
    photos = defaultdict(dict)
    for f in sorted((V / "test" / "images").glob("*.jpg")):
        photos[f.stem.rsplit("_", 1)[0]][f.stem[-1]] = f
    tot_all = dict(bolls=0, found=0, open=0, open_found=0, extra=0)
    for ph, views in photos.items():
        sheet = Image.new("RGB", (2 * S, 2 * S + 60), "white")
        tot = dict(bolls=0, found=0, open=0, open_found=0, extra=0)
        for i, d in enumerate("NESW"):
            f = views[d]
            im = Image.open(f).convert("RGB").resize((1440, 1440), Image.LANCZOS); dr = ImageDraw.Draw(im)
            p = [(c, s, b) for c, s, b in T.detect(m, W8, f, CUT) if max(b[2] - b[0], b[3] - b[1]) >= MIN_PX]
            gt = [x for x in g[f.stem] if len(x) == 2 and max(x[1][2] - x[1][0], x[1][3] - x[1][1]) >= MIN_PX]
            ig = [x[1] for x in g[f.stem] if len(x) == 3]
            used, found, of = set(), 0, 0
            for gc, gb in gt:
                best = max(((E.iou(gb, b), j) for j, (c, s, b) in enumerate(p) if j not in used), default=(0, -1))
                ok = best[0] >= 0.5
                if ok:
                    used.add(best[1]); found += 1; of += gc == 0
                dr.rectangle(gb, outline=(255, 230, 0) if ok else (255, 40, 40), width=3)
            extra = sum(1 for j, (c, s, b) in enumerate(p) if j not in used and not any(E.iou(b, x) >= 0.3 for x in ig))
            for c, s, b in p:
                dr.rectangle(b, outline=(255, 79, 216) if c == 0 else (47, 208, 255), width=2)
            for b in ig:
                dr.rectangle(b, outline=(150, 150, 150), width=2)
            no = sum(gc == 0 for gc, _ in gt)
            dr.rectangle((0, 0, 1440, 46), fill=(0, 0, 0))
            dr.text((10, 8), f"{d}:  bolls {len(gt)} (open {no})   found {found} ({100 * found / max(len(gt), 1):.0f}%)   "
                             f"missed {len(gt) - found}   extra boxes {extra}", fill="white", font=font(28))
            for k, v in (("bolls", len(gt)), ("found", found), ("open", no), ("open_found", of), ("extra", extra)):
                tot[k] += v; tot_all[k] += v
            sheet.paste(im.resize((S, S)), ((i % 2) * S, (i // 2) * S + 60))
        dr = ImageDraw.Draw(sheet)
        dr.text((10, 6), f"{RUN}  TEST  {ph}  (never trained on)   bolls {tot['bolls']}, found {tot['found']} "
                         f"({100 * tot['found'] / max(tot['bolls'], 1):.0f}%), open found {tot['open_found']}/{tot['open']}, "
                         f"extra boxes {tot['extra']}", fill="black", font=font(28))
        dr.text((10, 38), "yellow = your boll, found   red = your boll, MISSED   pink = model open   cyan = model closed   "
                          f"grey = hidden (ignored)   cut-off {CUT}, bolls >= {MIN_PX} px", fill=(80, 80, 80), font=font(18))
        sheet.save(OUT / f"{ph}_4pov.jpg", quality=90)
        print(f"  {ph}: found {tot['found']}/{tot['bolls']}  open {tot['open_found']}/{tot['open']}  extra {tot['extra']}", flush=True)
    t = tot_all
    print(f"ALL test: found {t['found']}/{t['bolls']} ({100 * t['found'] / t['bolls']:.0f}%), open {t['open_found']}/{t['open']}, "
          f"extra {t['extra']}\nSheets: {OUT}")


if __name__ == "__main__":
    main()
