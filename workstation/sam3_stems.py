"""
SAM 3 stem search on the field views (17 Dec 2026, user said yes).

SAM 3 ("plant stem", "leaf stalk") runs on every 1440 px view (repo povs\ originals) in 644 px tiles.
Each SAM 3 leaf outline (sam3_yolo_disease\<plant>\<date>\<view>_polygons.json) gets stem_cover = share of its
pixels inside a stem mask. Outlines with stem_cover >= 0.5 are suggested as not_leaf.
Field crops on the re-check page are matched to outlines:
  r3_<uid>  -> field_labels\items.json (view, obj)
  field_<k> -> the 13 Dec field reviews, numbered as train_disease_field3.field_leaves() numbers them
Old crops (dataset_cls) have no outline and are not checked. No training; nothing in the datasets changes.

  C:\\AgriEYE\\.venv\\Scripts\\python.exe C:\\AgriEYE\\sam3_stems.py
-> C:\\AgriEYE\\disease_autolabel\\recheck\\sam3_stems.json  {"outlines": {"<view>|<obj>": cover}, "recheck": {id: cover}}
   C:\\AgriEYE\\disease_autolabel\\recheck\\stem_masks\\<view>.png (stem masks, for checking)
"""
import csv
import glob
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, r"C:\AgriEYE")
from sam3_autolabel import make_tiles

AO = Path(r"C:\AgriEYE\repo\data\agrieye_output")
SAM = AO / "sam3_yolo_disease"
POVS = AO / "povs"
D = Path(r"C:\AgriEYE\disease_autolabel\recheck")
FL = Path(r"C:\AgriEYE\disease_autolabel\field_labels")
MODEL = Path(r"C:\Users\Bharath\Downloads\sam3.pt")
PROMPTS = ["plant stem", "leaf stalk"]
TILE = 644


def field_review_outlines():
    """field_<k> -> (view, leaf_id), same order as train_disease_field3.field_leaves()."""
    out = []
    lc = AO / "lighting_check"
    s = {r["item"]: r for r in csv.DictReader(open(lc / "sample.csv"))}
    for r in csv.DictReader(open(lc / "answers.csv")):
        if r["you"] in ("diseased", "healthy"):
            x = s[r["item"]]; out.append((x["view"], int(x["leaf_id"])))
    for d in ("leaf_review", "leaf_review_2"):
        items = json.load(open(AO / d / "items.json"))
        for r in csv.DictReader(open(AO / d / "answers.csv")):
            if r["answer"] in ("diseased", "healthy", "not_leaf"):
                x = items[int(r["id"])]; out.append((x["view"], int(x["leaf_id"])))
    return {f"field_{k}": v for k, v in enumerate(out)}


def main():
    from ultralytics.models.sam import SAM3SemanticPredictor
    pred = SAM3SemanticPredictor(overrides=dict(conf=0.3, task="segment", mode="predict", model=str(MODEL),
                                                device="cuda", imgsz=TILE, save=False, verbose=False, half=True))
    (D / "stem_masks").mkdir(parents=True, exist_ok=True)
    cover, t0 = {}, time.time()
    views = sorted(SAM.glob("*/*/*_polygons.json"))
    for n, pj in enumerate(views):
        view = pj.name.replace("_polygons.json", "")
        img = Image.open(POVS / pj.parent.parent.name / pj.parent.name / f"{view}.jpg").convert("RGB")
        W, H = img.size
        stem = np.zeros((H, W), bool)
        for x0, y0, x1, y1 in make_tiles(W, H, TILE, 0.2):
            tile = np.ascontiguousarray(np.asarray(img.crop((x0, y0, x1, y1)))[:, :, ::-1])
            pred.set_image(tile)
            r = pred(text=PROMPTS); r = r[0] if isinstance(r, (list, tuple)) else r
            if r.masks is None or not len(r.masks):
                continue
            m = r.masks.data.cpu().numpy() > 0.5
            mm = m.any(axis=0)
            if mm.shape != (y1 - y0, x1 - x0):
                mm = np.asarray(Image.fromarray(mm.astype(np.uint8) * 255).resize((x1 - x0, y1 - y0))) > 127
            stem[y0:y1, x0:x1] |= mm
        Image.fromarray(stem.astype(np.uint8) * 255).save(D / "stem_masks" / f"{view}.png")
        for p in json.load(open(pj)):
            lm = Image.new("L", (W, H), 0)
            ImageDraw.Draw(lm).polygon([tuple(xy) for xy in p["polygon"]], fill=1)
            lm = np.asarray(lm, bool); k = lm.sum()
            cover[f"{view}|{p['id']}"] = round(float((lm & stem).sum() / k), 3) if k else 0.0
        if (n + 1) % 10 == 0:
            print(f"{n + 1}/{len(views)} views  {time.time() - t0:.0f}s", flush=True)
    # match re-check crops
    fr = field_review_outlines()
    r3 = {f"r3_{i['uid']}": (i["view"], i["obj"]) for i in json.load(open(FL / "items.json"))}
    rc = {}
    for it in json.load(open(D / "items.json")):
        vo = fr.get(it["key"]) or r3.get(it["key"])
        if vo and f"{vo[0]}|{vo[1]}" in cover:
            rc[it["id"]] = cover[f"{vo[0]}|{vo[1]}"]
    (D / "sam3_stems.json").write_text(json.dumps({"outlines": cover, "recheck": rc}), encoding="utf-8")
    print(f"done {len(views)} views in {time.time() - t0:.0f}s; outlines {len(cover)}, "
          f">=0.5 on stem: {sum(v >= 0.5 for v in cover.values())}; re-check crops matched {len(rc)}, "
          f"suggested not_leaf {sum(v >= 0.5 for v in rc.values())}")


if __name__ == "__main__":
    main()
