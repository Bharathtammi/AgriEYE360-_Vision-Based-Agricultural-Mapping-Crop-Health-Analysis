"""
Disease model "v2ext2" (17 Dec 2026, user said "train"): same as v2ext, but with the re-check labels
(C:\\AgriEYE\\disease_autolabel\\recheck\\recheck_answers.csv) and 5 answers:
  diseased / healthy / colour_cast / not_leaf / other   (other = yellow no spots + dry/crumpled + old other)
  "remove" crops (glare, washed out) are left out everywhere. early_disease had no labels.

Same split as v2ext (plant-visit groups), same copies, same tests A/B/C (relabelled, removed crops dropped).
Starts from v2's weights, 224 px, 60 epochs, patience 15, GPU.

  C:\\AgriEYE\\.venv\\Scripts\\python.exe C:\\AgriEYE\\train_disease_v2ext2.py build | train | compare
v2 stays the active model; nothing switches without the user's yes.
"""
import csv
import json
import re
import shutil
import sys
from collections import Counter
from pathlib import Path

W = Path(r"C:\AgriEYE\disease_autolabel")
SRC_DATA = W / "dataset_cls_v2ext"
SRC_TESTS = W / "v2ext_tests"
DATA = W / "dataset_cls_v2ext2"
TESTS = W / "v2ext2_tests"
MODELS = W / "models"
RUN = MODELS / "disease_cls_v2ext2"
V2 = MODELS / "disease_cls" / "weights" / "best.pt"
V2EXT = MODELS / "disease_cls_v2ext" / "weights" / "best.pt"
RC = W / "recheck"
CLASSES = ("diseased", "healthy", "colour_cast", "not_leaf", "other")
MAP = {"diseased": "diseased", "early_disease": "diseased", "healthy": "healthy", "colour_cast": "colour_cast",
       "not_leaf": "not_leaf", "other": "other", "yellow_nospots": "other", "dry_crumpled": "other",
       "remove": None, "unsure": None}
TEST_SETS = (("A_old835", "test A", "Test A - v2's own 835 test crops (the 86% test), re-checked labels"),
             ("B_field165", "test B", "Test B - 165 field leaves from review 2 (plant-visits never trained on)"),
             ("C_page1", "test C", "Test C - new field labels page 1 (review 3), field3 test plant-visits"))


def key_of(name):
    k = re.sub(r"^(field_\d+)_\d+\.png$", r"\1", name)
    return re.sub(r"^r3_(\d+)(_\d+)?\.png$", r"r3_\1", k)


def final_labels():
    items = json.load(open(RC / "items.json"))
    ans = {int(r["id"]): r["new_label"] for r in csv.DictReader(open(RC / "recheck_answers.csv"))}
    return {(it["where"], it["key"]): ans.get(it["id"], it["label"]) for it in items}


def build():
    lab = final_labels()
    for d in (DATA, TESTS):
        shutil.rmtree(d, ignore_errors=True)
    n, miss = Counter(), []
    jobs = [(SRC_DATA / s, f"train set ({s})", DATA / s) for s in ("train", "val")] + \
           [(SRC_TESTS / a, where, TESTS / a) for a, where, _ in TEST_SETS]
    for src, where, dst in jobs:
        for c in ("diseased", "healthy", "not_leaf", "other"):
            for f in sorted((src / c).glob("*.png")):
                k = (where, key_of(f.name))
                if k not in lab:
                    miss.append(str(f)); continue
                a = MAP[lab[k]]
                n[(where, a)] += 1
                if a is None:
                    continue
                (dst / a).mkdir(parents=True, exist_ok=True)
                shutil.copy2(f, dst / a / f.name)
    for s in ("train", "val"):
        for c in CLASSES:
            (DATA / s / c).mkdir(parents=True, exist_ok=True)
    print("files not on the re-check page:", len(miss), miss[:3])
    for k in sorted(n, key=str):
        print(k, n[k])
    for s in ("train", "val"):
        print(s, {c: len(list((DATA / s / c).glob("*.png"))) for c in CLASSES})
    for a, _, _ in TEST_SETS:
        print(a, {c: len(list((TESTS / a / c).glob("*.png"))) for c in CLASSES})


def train():
    import torch
    from ultralytics import YOLO
    assert torch.cuda.is_available(), "no GPU"
    m = YOLO(str(V2))                       # continue from v2's weights; last layer resized to 5 classes
    m.train(data=str(DATA), epochs=60, imgsz=224, batch=64, device=0, workers=2, patience=15,
            project=str(MODELS), name=RUN.name, exist_ok=True, seed=0)
    print("done:", RUN / "weights" / "best.pt")


def compare():
    from ultralytics import YOLO
    v2 = YOLO(str(V2)); ext = YOLO(str(V2EXT)); ext2 = YOLO(str(RUN / "weights" / "best.pt"))
    d2 = [k for k, v in v2.names.items() if v == "diseased"][0]
    L = ["Labels = after the 17 Dec re-check. 'remove' crops left out. Only 'diseased' counts as diseased;",
         "colour_cast, other (yellow/dry) and not_leaf all count as not diseased.",
         "v2 = old model (diseased if p >= 0.5). v2ext = 16 Dec, 4 answers. v2ext2 = this run, 5 answers.", ""]
    for name, _, desc in TEST_SETS:
        files = [(c, f) for c in CLASSES for f in sorted((TESTS / name / c).glob("*.png"))]
        if not files:
            continue
        imgs = [str(f) for _, f in files]; truth = [c for c, _ in files]
        p2 = [float(r.probs.data[d2]) for r in v2.predict(imgs, imgsz=224, verbose=False, batch=64)]
        preds = {"v2": ["diseased" if p >= 0.5 else "healthy" for p in p2],
                 "v2ext": [ext.names[int(r.probs.top1)] for r in ext.predict(imgs, imgsz=224, verbose=False, batch=64)],
                 "v2ext2": [ext2.names[int(r.probs.top1)] for r in ext2.predict(imgs, imgsz=224, verbose=False, batch=64)]}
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
            if mname == "v2ext2":
                line += f" | all 5 answers right {sum(t == p for t, p in zip(truth, pred))}/{len(truth)}"
                for c in CLASSES:
                    tc = [p for t, p in zip(truth, pred) if t == c]
                    if tc:
                        line += f"\n      {c:12s} {tc.count(c)}/{len(tc)} right, called: {dict(Counter(tc))}"
            L.append(line)
        L.append("")
    txt = "\n".join(L); print(txt); (RUN / "compare.txt").write_text(txt, encoding="utf-8")


if __name__ == "__main__":
    {"build": build, "train": train, "compare": compare}[sys.argv[1]]()
