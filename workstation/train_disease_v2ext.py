"""
Disease model "v2ext" (16 Dec 2026, user said "train"): the old model v2, extended to 4 answers
diseased / healthy / not_leaf / other, by continued training from v2's weights with the three reviews.

Reviews
  R1  15 Dec review of the old "diseased" crops   disease_autolabel/review_old_diseased/answers.csv
  R2  13 Dec field reviews (lighting check, rounds 1+2) = the field_ files of dataset_cls_field3 + field3_test
  R3  16 Dec new field labels, page 1 (pass 2)    disease_autolabel/field_labels/answers/answers_page1_pass2.csv
  yellow_nospots and dead -> other.

Split (nothing held out is trained on)
  train : R1 old train crops (answers) + old train healthy crops; R2 field train part (x3); R3 leaves of plant-visits
          in field3's train groups (x3)
  val   : R2 field val part + R3 leaves of field3's val groups      (best epoch chosen on field leaves)
  test A: v2's own 835 test crops (old val), with R1-corrected labels  -> "the 86% test"
  test B: field3_test, 165 field leaves (R2 test part)
  test C: R3 leaves of field3's test plant-visits

  C:\\AgriEYE\\.venv\\Scripts\\python.exe C:\\AgriEYE\\train_disease_v2ext.py build | train | compare
v2 stays the active model; nothing switches without the user's yes.
"""
import csv
import json
import os
import shutil
import sys
from collections import Counter
from pathlib import Path

W = Path(r"C:\AgriEYE\disease_autolabel")
F3 = W / "dataset_cls_field3"
DATA = W / "dataset_cls_v2ext"
TESTS = W / "v2ext_tests"
MODELS = W / "models"
RUN = MODELS / "disease_cls_v2ext"
V2 = MODELS / "disease_cls" / "weights" / "best.pt"
FL = W / "field_labels"
CLASSES = ("diseased", "healthy", "not_leaf", "other")
MAP = {"diseased": "diseased", "healthy": "healthy", "not_leaf": "not_leaf", "dead": "other",
       "yellow_nospots": "other", "other": "other"}
COPIES = 3


def r3_class(a):
    if a.startswith("diseased"):
        return "diseased"
    return MAP.get(a)            # unsure -> None


def build():
    for d in (DATA, TESTS):
        shutil.rmtree(d, ignore_errors=True)
    for s in ("train", "val"):
        for c in CLASSES:
            (DATA / s / c).mkdir(parents=True)
    n = Counter()
    r1 = {(r["split"], r["file"]): r["answer"] for r in csv.DictReader(open(W / "review_old_diseased" / "answers.csv"))}

    def put(src, dst):
        dst.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(src, dst)

    # R1 + old crops
    for split in ("train", "val"):
        for c in ("diseased", "healthy"):
            for f in sorted((F3 / split / c).glob("*.png")):
                if f.name.startswith("field_"):
                    continue
                a = MAP[r1[(split, f.name)]] if c == "diseased" else "healthy"
                if split == "train":
                    put(f, DATA / "train" / a / f.name); n[("train", "R1/old", a)] += 1
                else:
                    put(f, TESTS / "A_old835" / a / f.name); n[("testA", "R1/old", a)] += 1
    # R2 field leaves (train x3 copies already, val, test)
    for split in ("train", "val"):
        for c in ("diseased", "healthy", "not_leaf"):
            for f in sorted((F3 / split / c).glob("field_*.png")):
                put(f, DATA / split / c / f.name); n[(split, "R2", c)] += 1
    for c in ("diseased", "healthy", "not_leaf"):
        for f in sorted((W / "field3_test" / c).glob("*.png")):
            put(f, TESTS / "B_field165" / c / f.name); n[("testB", "R2", c)] += 1
    # R3 new field labels, split by field3's plant-visit groups
    groups = json.load(open(F3 / "split_groups.json"))
    items = {i["uid"]: i for i in json.load(open(FL / "items.json"))}
    for r in csv.DictReader(open(FL / "answers" / "answers_page1_pass2.csv")):
        u = int(r["uid"]); a = r3_class(r["answer"])
        if a is None:
            continue
        part = groups.get(f"{items[u]['plant']}|{items[u]['date']}", "train")
        src = FL / "crops" / f"{u}.png"
        if part == "test":
            put(src, TESTS / "C_page1" / a / f"r3_{u}.png"); n[("testC", "R3", a)] += 1
        else:
            for k in range(COPIES if part == "train" else 1):
                put(src, DATA / part / a / f"r3_{u}_{k}.png")
            n[(part, "R3", a)] += 1
    for k in sorted(n):
        print(k, n[k])
    for s in ("train", "val"):
        print(s, {c: len(list((DATA / s / c).glob("*.png"))) for c in CLASSES})


def train():
    import torch
    from ultralytics import YOLO
    assert torch.cuda.is_available(), "no GPU"
    m = YOLO(str(V2))                       # continue from v2's weights; last layer resized to 4 classes
    m.train(data=str(DATA), epochs=60, imgsz=224, batch=64, device=0, workers=2, patience=15,
            project=str(MODELS), name=RUN.name, exist_ok=True, seed=0)
    print("done:", RUN / "weights" / "best.pt")


def compare():
    from ultralytics import YOLO
    v2 = YOLO(str(V2)); ext = YOLO(str(RUN / "weights" / "best.pt"))
    d2 = [k for k, v in v2.names.items() if v == "diseased"][0]
    L = ["v2 = old model (diseased if p >= 0.5, as in the 86% figure). v2ext = v2 extended to 4 answers.",
         "'other' = yellow no spots or dry/dead; it is never counted as diseased.", ""]
    for name, desc in (("A_old835", "Test A - v2's own 835 test crops, labels corrected by review 1 (the 86% test)"),
                       ("B_field165", "Test B - 165 field leaves from review 2 (plant-visits never trained on)"),
                       ("C_page1", "Test C - new field labels page 1 (review 3), field3 test plant-visits")):
        files = [(c, f) for c in CLASSES for f in sorted((TESTS / name / c).glob("*.png"))]
        if not files:
            continue
        imgs = [str(f) for _, f in files]; truth = [c for c, _ in files]
        p2 = [float(r.probs.data[d2]) for r in v2.predict(imgs, imgsz=224, verbose=False, batch=64)]
        preds = {"v2": ["diseased" if p >= 0.5 else "healthy" for p in p2],
                 "v2ext": [ext.names[int(r.probs.top1)] for r in ext.predict(imgs, imgsz=224, verbose=False, batch=64)]}
        L += [f"== {desc}", f"   {len(files)} leaves: {dict(Counter(truth))}"]
        for mname, pred in preds.items():
            calls = [t for t, p in zip(truth, pred) if p == "diseased"]
            real = [p for t, p in zip(truth, pred) if t == "diseased"]
            wrong = Counter(t for t, p in zip(truth, pred) if p == "diseased" and t != "diseased")
            line = (f"   {mname:6s} diseased calls right {calls.count('diseased')}/{len(calls)}"
                    f" = {100 * calls.count('diseased') / max(1, len(calls)):.0f}%")
            if real:
                line += f" | diseased found {real.count('diseased')}/{len(real)} = {100 * real.count('diseased') / len(real):.0f}%"
            line += f" | wrong diseased calls by truth: {dict(wrong)}"
            if mname == "v2ext":
                line += f" | all 4 answers right {sum(t == p for t, p in zip(truth, pred))}/{len(truth)}"
            L.append(line)
        L.append("")
    txt = "\n".join(L); print(txt); (RUN / "compare.txt").write_text(txt, encoding="utf-8")


if __name__ == "__main__":
    {"build": build, "train": train, "compare": compare}[sys.argv[1]]()
