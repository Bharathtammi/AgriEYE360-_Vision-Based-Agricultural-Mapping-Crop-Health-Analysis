r"""
Build data_native_oldlabels (14 Dec 2026): the boll labels as they were BEFORE the 13 Dec cleaning, for run y11_oldlabels80.

  C:\AgriEYE\.venv\Scripts\python.exe C:\AgriEYE\build_oldlabels_set.py

The 13 Dec cleaning painted removed TRAIN bolls grey in the pictures. Here those grey patches are filled back in from the
1440 px copy of the same view (repo povs/ or pov_dataset/views/), enlarged to the full size. Only grey INSIDE a box the
cleaning removed is filled; older grey patches (hidden bolls from the November review) stay, as in y11's training data.
Views with no 1440 px copy (21 Jul views, 20 Aug diagonal views) keep their grey, and the old boxes on it are dropped.
Valid and test pictures were never greyed by the cleaning: copied as they are, with the old labels.
data_native itself is not changed.
"""
import re
import shutil
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

HOME = Path(r"C:\AgriEYE\agrieye_output\boll_detector")
NEW = HOME / "data_native"
OLD = Path(r"C:\AgriEYE\repo\data\agrieye_output\boll_detector\data_native\labels_before_cleaning_20261213")
R = Path(r"C:\AgriEYE\repo\data\agrieye_output")
DST = HOME / "data_native_oldlabels"
GREY = 114


def boxes(p, W, H):
    out = []
    if p.exists():
        for l in p.read_text().splitlines():
            v = l.split()
            if len(v) == 5:
                c, x, y, w, h = int(v[0]), *map(float, v[1:])
                out.append((c, (x - w / 2) * W, (y - h / 2) * H, (x + w / 2) * W, (y + h / 2) * H, l.strip()))
    return out


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    i = ix * iy; u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / u if u else 0


def is_grey(I, b):
    x1, y1, x2, y2 = [int(round(v)) for v in b]
    p = I[y1 + (y2 - y1) // 4:y2 - (y2 - y1) // 4, x1 + (x2 - x1) // 4:x2 - (x2 - x1) // 4]
    return p.size > 0 and p.std() < 3 and abs(p.mean() - GREY) < 6


idx = {}
for p in list((R / "povs").rglob("*.jpg")) + list((R / "pov_dataset" / "views").rglob("*.jpg")):
    idx.setdefault(p.stem, []).append(p)


def source(f, im):
    m = re.search(r"(\d{8}_\d{6})(?: - Copy)?_([NESW])$", f.stem)
    if not m:
        return None
    A = np.asarray(im.resize((1440, 1440), Image.LANCZOS)).astype(float)
    g = np.abs(A - GREY).max(axis=2) < 4
    best = None
    for c in idx.get(f"{m.group(1)}_{m.group(2)}", []):
        B = Image.open(c).convert("RGB")
        if B.size != (1440, 1440):
            continue
        d = np.abs(A - np.asarray(B).astype(float)).mean(axis=2)[~g].mean()
        if best is None or d < best[0]:
            best = (d, B)
    return best[1] if best and best[0] < 5 else None


def main():
    if DST.exists():
        shutil.rmtree(DST)
    for s in ("train", "valid", "test"):
        for sub in ("images", "labels"):
            (DST / s / sub).mkdir(parents=True)
    shutil.copytree(OLD / "test" / "ignore", DST / "test" / "ignore")
    for n in ("data.yaml", "split.csv", "view_quality.csv"):
        shutil.copy2(NEW / n, DST / n)
    for s in ("valid", "test"):
        for f in (NEW / s / "images").glob("*.jpg"):
            shutil.copy2(f, DST / s / "images" / f.name)
            shutil.copy2(OLD / s / "labels" / f"{f.stem}.txt", DST / s / "labels" / f"{f.stem}.txt")
    filled = dropped = views = kept = 0
    log = ["view,old_boxes,greyed_by_cleaning,filled,dropped"]
    for f in sorted((NEW / "train" / "images").glob("*.jpg")):
        im = Image.open(f).convert("RGB"); W, H = im.size; I = np.asarray(im).astype(float)
        o = boxes(OLD / "train" / "labels" / f"{f.stem}.txt", W, H)
        n = boxes(NEW / "train" / "labels" / f"{f.stem}.txt", W, H)
        greyed = [b for b in o if not any(iou(b[1:5], nb[1:5]) > 0.5 for nb in n) and is_grey(I, b[1:5])]
        keep = [b for b in o if b not in greyed]
        nf = nd = 0
        if greyed:
            src = source(f, im)
            if src is not None:
                big = np.asarray(src.resize((W, H), Image.LANCZOS)).astype(np.uint8)
                gm = Image.fromarray(((np.abs(I - GREY).max(axis=2) < 6) * 255).astype(np.uint8))
                gm = np.asarray(gm.filter(ImageFilter.MaxFilter(5))) > 0          # cover JPEG edge of the grey patch
                area = np.zeros((H, W), bool)
                for b in greyed:
                    x1, y1, x2, y2 = b[1:5]; mx = max(6, 0.1 * (x2 - x1)); my = max(6, 0.1 * (y2 - y1))
                    area[max(0, int(y1 - my)):int(y2 + my) + 1, max(0, int(x1 - mx)):int(x2 + mx) + 1] = True
                out = np.asarray(im).copy(); m = gm & area
                out[m] = big[m]
                im = Image.fromarray(out); I2 = out.astype(float)
                for b in greyed:
                    if is_grey(I2, b[1:5]):
                        nd += 1
                    else:
                        keep.append(b); nf += 1
            else:
                nd = len(greyed)
            views += 1
            im.save(DST / "train" / "images" / f.name, quality=95)
        else:
            shutil.copy2(f, DST / "train" / "images" / f.name)
        (DST / "train" / "labels" / f"{f.stem}.txt").write_text("".join(b[5] + "\n" for b in keep), encoding="utf-8")
        filled += nf; dropped += nd; kept += len(keep)
        if greyed:
            log.append(f"{f.name},{len(o)},{len(greyed)},{nf},{nd}")
    (DST / "restore_log.csv").write_text("\n".join(log) + "\n", encoding="utf-8")
    msg = (f"train: {views} views had grey patches from the cleaning; {filled} bolls filled back in, {dropped} left grey "
           f"(labels dropped); train boxes kept {kept}")
    (DST / "README.txt").write_text(__doc__ + "\n" + msg + "\n", encoding="utf-8")
    print(msg, "->", DST)


if __name__ == "__main__":
    main()
