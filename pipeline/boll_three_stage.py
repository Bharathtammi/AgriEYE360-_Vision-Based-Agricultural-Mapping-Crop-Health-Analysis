"""
THREE-STAGE boll counting: find everything -> checker removes wrong boxes -> a person checks the unsure ones.

  python boll_three_stage.py candidates   # 1. all 5 boll detectors at a very low cut-off on train / valid / test (cached)
  python boll_three_stage.py crops        #    candidate crops for the checker, labelled automatically from the hand labels
  python boll_three_stage.py train        # 2. train the checker (YOLO11n-cls: open_boll / closed_boll / not_boll)
  python boll_three_stage.py eval         #    score the whole pipeline on the TEST pictures (fair 12 + all 16)
  python boll_three_stage.py review       # 3. review page with the unsure boxes of the test pictures

STAGE 1  candidates = every box of the 5 detectors (y11, tile80, y26, y26p2, y11_lightA) with confidence >= CAND_CONF,
         merged across models (overlap >= 0.5 -> one box, highest score kept; 'votes' = how many models found it).
STAGE 2  checker = image classifier on a zoomed crop of each candidate (box + context), 3 classes.
         Training crops come only from TRAIN pictures (classifier validation = VALID pictures); test is never used.
         A candidate's class comes from the hand labels: overlap >= 0.5 with a label -> that class; on a hidden (grey)
         boll or a half-overlap -> left out (unclear); no label near it -> not_boll.
STAGE 3  boxes the checker is unsure about (boll probability between REVIEW_LOW and REVIEW_HIGH) go to a yes/no page.
Output: agrieye_output/boll_detector/three_stage/
"""
import argparse
import json
import random
import shutil
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

import train_visit as T
import eval_roboflow_detect as E

ROOT = Path(__file__).resolve().parent
V = T.HOME / "data_native"
OUT = T.HOME / "three_stage"
RUNS = {"y11": dict(grid=3), "tile80_active": dict(tile=True), "y26": dict(grid=3), "y26p2": dict(grid=3),
        "y11_lightA": dict(grid=3)}
CAND_CONF = 0.01
CROP = 160                     # checker input size
NOT_BOLL_PER_BOLL = 3          # cap on not_boll crops per real boll (train), keeps the classes balanced
GREY = 114
REVIEW_LOW, REVIEW_HIGH = 0.3, 0.7


def split_pics(s):
    return sorted((V / s / "images").glob("*.jpg"))


# ------------------------------------------------------------------------------------------------ stage 1
def model_preds(run, s):
    """{picture stem: [(cls, conf, box)]} of one model on one split, cached in three_stage/preds_<run>_<split>.json."""
    f = OUT / f"preds_{run}_{s}.json"
    have = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
    pics = split_pics(s)
    todo = [p for p in pics if p.stem not in have]
    if todo:
        cache = V / "runs" / run / f"pred_{s}.json"            # valid / test predictions from earlier scoring
        if s != "train" and cache.exists():
            old = json.loads(cache.read_text())
            for p in todo:
                if p.stem in old:
                    have[p.stem] = [[c, sc, b] for c, sc, b in old[p.stem]]
            todo = [p for p in todo if p.stem not in have]
    if todo:
        from ultralytics import YOLO
        w = V / "runs" / run / "weights" / "best.pt"
        m = YOLO(str(w))
        for i, p in enumerate(todo, 1):
            have[p.stem] = [[c, round(sc, 4), [round(v, 1) for v in b]] for c, sc, b in T.detect(m, w, p, CAND_CONF)]
            if i % 10 == 0 or i == len(todo):
                print(f"    {run} {s}: {i}/{len(todo)}", flush=True)
                f.write_text(json.dumps(have), encoding="utf-8")
    return have


def candidates():
    OUT.mkdir(parents=True, exist_ok=True)
    allc = {}
    for s in ("train", "valid", "test"):
        P = {r: model_preds(r, s) for r in RUNS}
        for p in split_pics(s):
            boxes = [(c, sc, tuple(b), r) for r in RUNS for c, sc, b in P[r].get(p.stem, []) if sc >= CAND_CONF]
            kept = E.nms([(0, sc, b, c, r) for c, sc, b, r in boxes], 0.5)
            allc[f"{s}/{p.stem}"] = [dict(box=[round(v, 1) for v in k[2]], score=round(k[1], 4), det_cls=int(k[3]),
                                          votes=len({r for c, sc, b, r in boxes if E.iou(b, k[2]) >= 0.5}))
                                     for k in kept]
        print(f"  {s}: {sum(len(v) for k, v in allc.items() if k.startswith(s + '/'))} candidates", flush=True)
    (OUT / "candidates.json").write_text(json.dumps(allc), encoding="utf-8")


# ------------------------------------------------------------------------------------------------ stage 2
def crop_of(im, box, k):
    x1, y1, x2, y2 = [v * k for v in box]
    r = max(x2 - x1, y2 - y1, 12 * k) * 0.9                  # box + context, square
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    return im.crop((int(cx - r), int(cy - r), int(cx + r), int(cy + r))).resize((CROP, CROP), Image.LANCZOS)


def auto_label(c, gt, im, k):
    """open_boll / closed_boll / not_boll / None (unclear: left out)."""
    best = max([(E.iou(c["box"], gb), gc, ig) for gc, gb, ig in gt], default=(0, None, False))
    if best[0] >= 0.5:
        return None if best[2] else ("open_boll" if best[1] == 0 else "closed_boll")
    if best[0] >= 0.15:
        return None                                           # half on a boll: unclear
    x1, y1, x2, y2 = [int(v * k) for v in c["box"]]
    a = np.asarray(im.crop((x1, y1, max(x1 + 1, x2), max(y1 + 1, y2)))).astype(int)
    if (np.abs(a - GREY).max(axis=2) <= 3).mean() > 0.2:
        return None                                           # on a greyed-out hidden boll
    return "not_boll"


def gts_of(s, stem):
    g = [(c, b, False) for c, b in E.ground_truth(V / s / "labels" / f"{stem}.txt", 1440, 1440)]
    ig = V / s / "ignore" / f"{stem}.txt"
    if ig.exists():
        g += [(c, b, True) for c, b in E.ground_truth(ig, 1440, 1440)]
    return g


def crops():
    cand = json.loads((OUT / "candidates.json").read_text(encoding="utf-8"))
    D = OUT / "cls_data"
    if D.exists():
        shutil.rmtree(D)
    rng = random.Random(0); cnt = Counter()
    for s, dst in (("train", "train"), ("valid", "val")):
        rows = []
        for p in split_pics(s):
            im = Image.open(p).convert("RGB"); k = im.width / 1440
            gt = gts_of(s, p.stem)
            for i, c in enumerate(cand[f"{s}/{p.stem}"]):
                lab = auto_label(c, gt, im, k)
                if lab:
                    rows.append((p, i, c, lab))
        bolls = sum(r[3] != "not_boll" for r in rows)
        nb = [j for j, r in enumerate(rows) if r[3] == "not_boll"]
        keep = set(j for j, r in enumerate(rows) if r[3] != "not_boll") | \
            set(rng.sample(nb, min(len(nb), NOT_BOLL_PER_BOLL * bolls)))
        ims = {}
        for j, (p, i, c, lab) in enumerate(rows):
            if j not in keep:
                continue
            if p not in ims:
                ims.clear(); ims[p] = Image.open(p).convert("RGB")
            im = ims[p]
            (D / dst / lab).mkdir(parents=True, exist_ok=True)
            crop_of(im, c["box"], im.width / 1440).save(D / dst / lab / f"{p.stem}_{i}.jpg", quality=92)
            cnt[(dst, lab)] += 1
    for k_, v in sorted(cnt.items()):
        print(f"  {k_[0]:<6}{k_[1]:<12}{v:>7}")


def train():
    from ultralytics import YOLO
    w = ROOT / "__pycache__" / "yolo11n-cls.pt"
    m = YOLO(str(w) if w.exists() else "yolo11n-cls.pt")
    m.train(data=str(OUT / "cls_data"), imgsz=CROP, epochs=30, patience=8, batch=64, device="cpu", workers=2,
            project=str(OUT), name="checker", exist_ok=True, seed=0, fliplr=0.5, hsv_v=0.2, verbose=False, plots=True)


# ------------------------------------------------------------------------------------------------ eval
def checker_scores(split):
    """p(open), p(closed), p(not) for every candidate of a split (cached)."""
    f = OUT / f"checker_{split}.json"
    if f.exists():
        return json.loads(f.read_text(encoding="utf-8"))
    from ultralytics import YOLO
    m = YOLO(str(OUT / "checker" / "weights" / "best.pt"))
    names = m.names
    cand = json.loads((OUT / "candidates.json").read_text(encoding="utf-8"))
    out = {}
    for p in split_pics(split):
        im = Image.open(p).convert("RGB"); k = im.width / 1440
        cs = cand[f"{split}/{p.stem}"]
        res = m.predict([crop_of(im, c["box"], k) for c in cs], imgsz=CROP, device="cpu", verbose=False) if cs else []
        out[p.stem] = [{names[j]: round(float(r.probs.data[j]), 4) for j in names} for r in res]
    f.write_text(json.dumps(out), encoding="utf-8")
    return out


def pipeline(split, t):
    """Accepted boxes per picture: boll probability >= t, class = more likely of open/closed, then one box per boll."""
    cand = json.loads((OUT / "candidates.json").read_text(encoding="utf-8"))
    sc = checker_scores(split)
    out = {}
    for p in split_pics(split):
        acc = []
        for c, pr in zip(cand[f"{split}/{p.stem}"], sc[p.stem]):
            pb = pr["open_boll"] + pr["closed_boll"]
            if pb >= t:
                acc.append((0 if pr["open_boll"] >= pr["closed_boll"] else 1, pb, c["box"]))
        out[p.stem] = [(c, s, b) for c, s, b in E.nms(acc, 0.4)]
    return out


def count(preds, keys, g):
    S = Counter()
    for k in keys:
        gt = [(c, b) for c, b, *ig in g[k] if not (ig and ig[0])]
        ign = [b for c, b, *ig in g[k] if ig and ig[0]]
        used = [False] * len(gt)
        for c, s, b in sorted(preds.get(k, []), key=lambda x: -x[1]):
            best, bi = 0, -1
            for i, (gc, gb) in enumerate(gt):
                if not used[i] and E.iou(b, gb) > best:
                    best, bi = E.iou(b, gb), i
            if best >= 0.5:
                used[bi] = True; S["right" if gt[bi][0] == c else "class_swapped"] += 1
                S[f"right_{'open' if gt[bi][0] == 0 else 'closed'}"] += gt[bi][0] == c
            elif not any(E.iou(b, z) >= 0.3 for z in ign):
                S["wrong"] += 1
        S["hand"] += len(gt); S["hand_open"] += sum(c == 0 for c, _ in gt)
        S["missed"] += used.count(False)
    return S


def evaluate():
    g = T.gts(V / "test" / "images")
    fair = [k for k in g if not k.startswith("P01_2026-07-31")]
    y11 = T.predict(V / "runs" / "y11", V / "test" / "images", 800, False, False, 3)
    L = ["THREE-STAGE pipeline on the TEST pictures (boxes right = overlap >= 0.5 with a hand label, right class)", ""]
    for title, keys in (("FAIR 12 pictures", fair), ("ALL 16 pictures", list(g))):
        L += [title, f"  {'method':<34}{'found right':>12}{'open':>9}{'closed':>9}{'missed':>8}{'wrong':>7}{'swapped':>9}"]

        def line(name, P):
            S = count(P, keys, g)
            L.append(f"  {name:<34}{S['right']:>5}/{S['hand']:<4}{100 * S['right'] / S['hand']:>3.0f}%"
                     f"{S['right_open']:>5}/{S['hand_open']:<3}{S['right_closed']:>5}/{S['hand'] - S['hand_open']:<3}"
                     f"{S['missed']:>8}{S['wrong']:>7}{S['class_swapped']:>9}")
        line("YOLO11n alone, cut-off 0.25", {k: [x for x in v if x[1] >= 0.25] for k, v in y11.items()})
        for t in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8):
            line(f"5 detectors + checker >= {t}", pipeline("test", t))
        L.append("")
    cand = json.loads((OUT / "candidates.json").read_text(encoding="utf-8"))
    sc = checker_scores("test")
    unsure = sum(REVIEW_LOW <= pr["open_boll"] + pr["closed_boll"] < REVIEW_HIGH for k in fair for pr in sc[k])
    L.append(f"Stage 3: boxes the checker is unsure about ({REVIEW_LOW}-{REVIEW_HIGH}) on the fair 12 pictures: "
             f"{unsure} (= {unsure / len(fair):.0f} per picture to check by hand)")
    txt = "\n".join(L)
    print(txt)
    (OUT / "report.txt").write_text(txt + "\n", encoding="utf-8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["candidates", "crops", "train", "eval", "review"])
    a = ap.parse_args()
    dict(candidates=candidates, crops=crops, train=train, eval=evaluate,
         review=lambda: print("review page: built after eval picks the thresholds"))[a.cmd]()
