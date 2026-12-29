"""
Disease model "field3" (13 Dec 2026, user said "train"): 3 answers - diseased / healthy / not_leaf.

Data
  old hand-sorted crops = the v2 dataset (disease_autolabel/dataset_cls, its own train/val split)
  + FIELD leaves judged by the user, cut exactly as the field run cuts them (SAM 3 outline on black):
      lighting check (120), leaf review round 1 (300), round 2 (300) - answers diseased / healthy / not_leaf
  Field leaves are split by PLANT + VISIT (all leaves of one plant on one date in one part):
      ~60 % train (x3 copies so they weigh more), ~15 % val (best epoch), ~25 % TEST (never trained on).
  not_leaf = only the user's 'not a leaf' field outlines (x3 in train).

  python train_disease_field3.py build     # disease_autolabel/dataset_cls_field3 + field_test/ (no training)
  python train_disease_field3.py train     # YOLO11n-cls, same settings as v2 -> models/disease_cls_field3
  python train_disease_field3.py compare   # v2 vs field3 on the field TEST leaves -> models/disease_cls_field3/compare.txt
v2 (models/disease_cls) is never touched; the pipeline switches only after the user says yes.
"""
import csv
import json
import random
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

import pipeline as P

ROOT = Path(__file__).resolve().parent
AO = ROOT / "agrieye_output"
OLD = P.WORK / "dataset_cls"
DATA = P.WORK / "dataset_cls_field3"
TEST = P.WORK / "field3_test"
RUN = P.MODELS / "disease_cls_field3"
BASE = ROOT / "__pycache__" / "yolo11n-cls.pt"
CLASSES = ("diseased", "healthy", "not_leaf")
COPIES = 3


def field_leaves():
    """[(group 'plant|date', answer, crop path)] of every field leaf the user judged."""
    out = []
    lc = AO / "lighting_check"
    s = {r["item"]: r for r in csv.DictReader(open(lc / "sample.csv"))}
    for r in csv.DictReader(open(lc / "answers.csv")):
        if r["you"] in ("diseased", "healthy"):
            x = s[r["item"]]; out.append((f"{x['plant']}|{x['date']}", r["you"], lc / "crops" / f"{r['item']}.png"))
    for d in ("leaf_review", "leaf_review_2"):
        items = json.load(open(AO / d / "items.json"))
        for r in csv.DictReader(open(AO / d / "answers.csv")):
            a = r["answer"]
            if a in CLASSES:
                x = items[int(r["id"])]
                out.append((f"{x['plant']}|{x['date']}", a, AO / d / "crops" / f"{r['id']}.png"))
    return out


def build():
    for d in (DATA, TEST):
        shutil.rmtree(d, ignore_errors=True)
    n = Counter()
    for split in ("train", "val"):
        for c in CLASSES:
            (DATA / split / c).mkdir(parents=True, exist_ok=True)
        for c in ("diseased", "healthy"):
            for f in (OLD / split / c).glob("*.png"):
                shutil.copy2(f, DATA / split / c / f.name); n[(split, "old", c)] += 1
    L = field_leaves()
    groups = sorted({g for g, _, _ in L})
    rng = random.Random(7); rng.shuffle(groups)
    # balanced split: groups go to the part that is furthest below its share of diseased leaves
    dis = Counter(g for g, a, _ in L if a == "diseased"); tot = Counter(g for g, _, _ in L)
    share = {"train": 0.60, "val": 0.15, "test": 0.25}; got = defaultdict(float); part = {}
    for g in sorted(groups, key=lambda g: -dis[g]):
        p = min(share, key=lambda k: got[k] / share[k])     # the part furthest below its share
        part[g] = p; got[p] += dis[g] + 0.1 * tot[g]
    for k, (g, a, f) in enumerate(L):
        p = part[g]
        if p == "test":
            (TEST / a).mkdir(parents=True, exist_ok=True); shutil.copy2(f, TEST / a / f"field_{k}.png")
        else:
            for c in range(COPIES if p == "train" else 1):
                shutil.copy2(f, DATA / p / a / f"field_{k}_{c}.png")
        n[(p, "field", a)] += 1
    (DATA / "split_groups.json").write_text(json.dumps(part, indent=1), encoding="utf-8")
    for k in sorted(n):
        print(k, n[k])
    print("field test groups:", sorted(g for g in part if part[g] == "test"))


def train():
    from ultralytics import YOLO
    m = YOLO(str(BASE))
    m.train(data=str(DATA), epochs=40, imgsz=P.CLS_IMGSZ, batch=32, device="cpu", workers=2, patience=10,
            project=str(P.MODELS), name=RUN.name, exist_ok=True)
    print("done:", RUN / "weights" / "best.pt")


def compare():
    from ultralytics import YOLO
    files = [(c, f) for c in CLASSES for f in sorted((TEST / c).glob("*.png"))]
    imgs = [str(f) for _, f in files]; truth = [c for c, _ in files]
    v2 = YOLO(str(P.CLS_MODEL)); f3 = YOLO(str(RUN / "weights" / "best.pt"))
    d2 = [k for k, v in v2.names.items() if v == "diseased"][0]
    p2 = [float(r.probs.data[d2]) for r in v2.predict(imgs, imgsz=P.CLS_IMGSZ, verbose=False)]
    pred2 = ["diseased" if p >= 0.6 else "healthy" for p in p2]          # v2 as the pipeline uses it now
    pred3 = [f3.names[int(r.probs.top1)] for r in f3.predict(imgs, imgsz=P.CLS_IMGSZ, verbose=False)]
    L = [f"FIELD TEST: {len(files)} field leaves from plant-visits never trained on: {dict(Counter(truth))}", ""]
    for name, pred in (("v2 (now, p>=0.6)", pred2), ("field3 (new)", pred3)):
        calls = [t for t, p in zip(truth, pred) if p == "diseased"]
        real = [p for t, p in zip(truth, pred) if t == "diseased"]
        nl = [p for t, p in zip(truth, pred) if t == "not_leaf"]
        leaves = [(t, p) for t, p in zip(truth, pred) if t != "not_leaf"]
        L += [f"== {name}",
              f"  'diseased' calls that are diseased : {calls.count('diseased')}/{len(calls)} = {100 * calls.count('diseased') / max(1, len(calls)):.0f}%",
              f"  diseased leaves found              : {real.count('diseased')}/{len(real)} = {100 * real.count('diseased') / max(1, len(real)):.0f}%",
              f"  non-leaves rejected                : {nl.count('not_leaf')}/{len(nl)}  (called diseased: {nl.count('diseased')})",
              f"  real leaves kept as leaves         : {sum(p != 'not_leaf' for _, p in leaves)}/{len(leaves)}",
              f"  all 3 answers right                : {sum(t == p for t, p in zip(truth, pred))}/{len(truth)}", ""]
    txt = "\n".join(L); print(txt); (RUN / "compare.txt").write_text(txt, encoding="utf-8")


if __name__ == "__main__":
    {"build": build, "train": train, "compare": compare}[sys.argv[1] if len(sys.argv) > 1 else "build"]()
