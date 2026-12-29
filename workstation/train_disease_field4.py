"""
Disease model "field4" (15 Dec 2026, user said "train"): 4 answers - diseased / healthy / not_leaf / other.

Changes from field3
  - the 1,259 old "diseased" crops were re-sorted by the user (review_old_diseased/answers.csv):
      diseased -> diseased, healthy -> healthy, not_leaf -> not_leaf,
      dead + yellow_nospots -> other (file names start dead_ / yellow_; never counted as diseased)
  - val = FIELD leaves only (the 4 field3 val plant-visits), so the best epoch is chosen on field pictures;
    all old crops (train + old val) go to train
  - YOLO11s-cls, 320 px, GPU
  - test = the same 165 field leaves as field3 (disease_autolabel/field3_test), never trained on

  C:\\AgriEYE\\.venv\\Scripts\\python.exe C:\\AgriEYE\\train_disease_field4.py build
  C:\\AgriEYE\\.venv\\Scripts\\python.exe C:\\AgriEYE\\train_disease_field4.py train
  C:\\AgriEYE\\.venv\\Scripts\\python.exe C:\\AgriEYE\\train_disease_field4.py compare
v2 (models/disease_cls) stays the active model; nothing switches without the user's yes.
"""
import csv
import shutil
import sys
from collections import Counter
from pathlib import Path

W = Path(r"C:\AgriEYE\disease_autolabel")
F3 = W / "dataset_cls_field3"
DATA = W / "dataset_cls_field4"
TEST = W / "field3_test"
MODELS = W / "models"
RUN = MODELS / "disease_cls_field4"
ANSWERS = W / "review_old_diseased" / "answers.csv"
CLASSES = ("diseased", "healthy", "not_leaf", "other")
MAP = {"diseased": "diseased", "healthy": "healthy", "not_leaf": "not_leaf", "dead": "other", "yellow_nospots": "other"}
PREFIX = {"dead": "dead_", "yellow_nospots": "yellow_"}


def build():
    shutil.rmtree(DATA, ignore_errors=True)
    for s in ("train", "val"):
        for c in CLASSES:
            (DATA / s / c).mkdir(parents=True)
    n = Counter()
    ans = {(r["split"], r["file"]): r["answer"] for r in csv.DictReader(open(ANSWERS))}
    for split in ("train", "val"):
        for c in ("diseased", "healthy", "not_leaf"):
            for f in sorted((F3 / split / c).glob("*.png")):
                if f.name.startswith("field_"):                     # field leaves keep their split
                    shutil.copy2(f, DATA / split / c / f.name); n[(split, "field", c)] += 1
                    continue
                a = ans[(split, f.name)] if c == "diseased" else c   # old crops -> train
                dst = MAP[a]
                shutil.copy2(f, DATA / "train" / dst / (PREFIX.get(a, "") + f.name)); n[("train", "old", dst)] += 1
    for k in sorted(n):
        print(k, n[k])
    for s in ("train", "val"):
        print(s, {c: len(list((DATA / s / c).glob("*.png"))) for c in CLASSES})


def train():
    import torch
    from ultralytics import YOLO
    assert torch.cuda.is_available(), "no GPU"
    m = YOLO(r"C:\AgriEYE\yolo11s-cls.pt")       # downloaded by ultralytics if missing
    m.train(data=str(DATA), epochs=60, imgsz=320, batch=32, device=0, workers=2, patience=15,
            project=str(MODELS), name=RUN.name, exist_ok=True, seed=0)
    print("done:", RUN / "weights" / "best.pt")


def compare():
    from ultralytics import YOLO
    files = [(c, f) for c in ("diseased", "healthy", "not_leaf") for f in sorted((TEST / c).glob("*.png"))]
    imgs = [str(f) for _, f in files]; truth = [c for c, _ in files]
    v2 = YOLO(str(MODELS / "disease_cls" / "weights" / "best.pt"))
    f3 = YOLO(str(MODELS / "disease_cls_field3" / "weights" / "best.pt"))
    f4 = YOLO(str(RUN / "weights" / "best.pt"))
    d2 = [k for k, v in v2.names.items() if v == "diseased"][0]
    p2 = [float(r.probs.data[d2]) for r in v2.predict(imgs, imgsz=224, verbose=False)]
    preds = {
        "v2 (active, p>=0.6)": ["diseased" if p >= 0.6 else "healthy" for p in p2],
        "field3": [f3.names[int(r.probs.top1)] for r in f3.predict(imgs, imgsz=224, verbose=False)],
        "field4 (new)": [f4.names[int(r.probs.top1)] for r in f4.predict(imgs, imgsz=320, verbose=False)],
    }
    L = [f"FIELD TEST: {len(files)} field leaves from plant-visits never trained on: {dict(Counter(truth))}",
         "field4 'other' (dry/dead, yellow no spots) counts as a leaf that is not diseased.", ""]
    for name, pred in preds.items():
        calls = [t for t, p in zip(truth, pred) if p == "diseased"]
        real = [p for t, p in zip(truth, pred) if t == "diseased"]
        nl = [p for t, p in zip(truth, pred) if t == "not_leaf"]
        hl = [p for t, p in zip(truth, pred) if t == "healthy"]
        L += [f"== {name}",
              f"  'diseased' calls that are diseased : {calls.count('diseased')}/{len(calls)} = {100 * calls.count('diseased') / max(1, len(calls)):.0f}%",
              f"  diseased leaves found              : {real.count('diseased')}/{len(real)} = {100 * real.count('diseased') / max(1, len(real)):.0f}%",
              f"  healthy leaves called diseased     : {hl.count('diseased')}/{len(hl)}",
              f"  non-leaves rejected                : {nl.count('not_leaf')}/{len(nl)}  (called diseased: {nl.count('diseased')})",
              f"  predictions                        : {dict(Counter(pred))}", ""]
    txt = "\n".join(L); print(txt); (RUN / "compare.txt").write_text(txt, encoding="utf-8")


if __name__ == "__main__":
    {"build": build, "train": train, "compare": compare}[sys.argv[1]]()
