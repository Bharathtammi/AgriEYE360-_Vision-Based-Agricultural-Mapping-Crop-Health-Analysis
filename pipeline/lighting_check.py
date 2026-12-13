"""
LIGHTING TEST for disease classifier v2: was it wrong more often on 4 Aug (17:07-17:26, evening)
than on 6 Aug (12:32-12:46, midday)?

Leaves = the SAM 3 outlines that v2 judged in the field run (agrieye_output/sam3_yolo_disease),
i.e. exactly what the pipeline reports in step 3b. They were never hand-labelled and v2 never trained on them.
Plants imaged on both days: P01, P02, P09, P10.

Sample: 15 leaves per plant per visit (120 total), stratified on v2's label:
  up to 8 v2-"diseased" + the rest v2-"healthy" (all diseased ones if fewer than 8). Fixed seed.
  -> rates are computed WITHIN v2's label (false-alarm rate among v2-diseased, miss rate among v2-healthy),
     which is valid for a stratified sample. The overall accuracy of the sample is NOT the field accuracy.

  python lighting_check.py build    # sample + crops -> agrieye_output/lighting_check/
  python lighting_check.py sort     # blind hand check: D diseased / H healthy / X not a leaf or can't tell,
                                    # Backspace = undo, Q = quit (saved after every key, resumable)
  python lighting_check.py report   # 2x2 counts per visit, false-alarm comparison (Fisher exact) -> report.txt
"""
import csv
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "agrieye_output" / "sam3_yolo_disease"
POVS = ROOT / "agrieye_output" / "povs"
OUT = ROOT / "agrieye_output" / "lighting_check"
PLANTS = ["P01", "P02", "P09", "P10"]
VISITS = {"2026-08-04": "4 Aug (17:07-17:26)", "2026-08-06": "6 Aug (12:32-12:46)"}
PER_GROUP, MAX_DIS, SEED = 15, 8, 20261201


def masked_crop(img, poly, box):
    x1, y1, x2, y2 = box
    m = Image.new("L", (x2 - x1, y2 - y1), 0)
    ImageDraw.Draw(m).polygon([(x - x1, y - y1) for x, y in poly], fill=255)
    out = Image.new("RGB", m.size)
    out.paste(img.crop((x1, y1, x2, y2)), mask=m)
    return out


def context_crop(img, poly, box, pad=1.0):
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    cx1, cy1 = max(0, int(x1 - pad * w)), max(0, int(y1 - pad * h))
    cx2, cy2 = min(img.width, int(x2 + pad * w)), min(img.height, int(y2 + pad * h))
    c = img.crop((cx1, cy1, cx2, cy2)).copy()
    ImageDraw.Draw(c).line([(x - cx1, y - cy1) for x, y in poly] + [(poly[0][0] - cx1, poly[0][1] - cy1)],
                           fill=(255, 0, 255), width=max(2, c.width // 150))
    return c


def build():
    rng = random.Random(SEED)
    (OUT / "crops").mkdir(parents=True, exist_ok=True)
    (OUT / "context").mkdir(parents=True, exist_ok=True)
    rows = []
    for plant in PLANTS:
        for date in VISITS:
            d = SRC / plant / date
            pool = []
            for f in sorted(d.glob("*_objects.csv")):
                stem = f.name[: -len("_objects.csv")]
                for r in csv.DictReader(open(f, newline="")):
                    if r["label"] in ("diseased", "healthy"):
                        pool.append((stem, r))
            dis = [p for p in pool if p[1]["label"] == "diseased"]
            hea = [p for p in pool if p[1]["label"] == "healthy"]
            nd = min(MAX_DIS, len(dis))
            pick = rng.sample(dis, nd) + rng.sample(hea, PER_GROUP - nd)
            for stem, r in pick:
                rows.append(dict(plant=plant, date=date, view=stem, leaf_id=r["id"], v2_label=r["label"],
                                 p_diseased=r["p_diseased"], needs_check=r["needs_check"],
                                 pool_diseased=len(dis), pool_judged=len(pool)))
            print(f"{plant} {date}: judged {len(pool)}, v2 diseased {len(dis)} -> sampled {nd} D + {PER_GROUP - nd} H")
    rng.shuffle(rows)                                    # blind order: plants and visits mixed
    polys, imgs = {}, {}
    for k, r in enumerate(rows, 1):
        r["item"] = f"{k:03d}"
        key = (r["plant"], r["date"], r["view"])
        if key not in polys:
            polys[key] = {str(o["id"]): o["polygon"]
                          for o in json.load(open(SRC / r["plant"] / r["date"] / f"{r['view']}_polygons.json"))}
            imgs[key] = Image.open(POVS / r["plant"] / r["date"] / f"{r['view']}.jpg").convert("RGB")
        img, poly = imgs[key], polys[key][r["leaf_id"]]
        obj = next(o for o in csv.DictReader(open(SRC / r["plant"] / r["date"] / f"{r['view']}_objects.csv"))
                   if o["id"] == r["leaf_id"])
        box = [int(obj[c]) for c in ("x1", "y1", "x2", "y2")]
        masked_crop(img, poly, box).save(OUT / "crops" / f"{r['item']}.png")
        context_crop(img, poly, box).save(OUT / "context" / f"{r['item']}.jpg", quality=92)
    fields = ["item", "plant", "date", "view", "leaf_id", "v2_label", "p_diseased", "needs_check",
              "pool_diseased", "pool_judged"]
    with open(OUT / "sample.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fields); w.writeheader(); w.writerows(rows)
    print(f"{len(rows)} leaves -> {OUT}")


def load_answers():
    p = OUT / "answers.csv"
    return {r["item"]: r["you"] for r in csv.DictReader(open(p))} if p.exists() else {}


def save_answers(ans):
    with open(OUT / "answers.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["item", "you"])
        for k in sorted(ans):
            w.writerow([k, ans[k]])


def sort():
    import tkinter as tk
    from PIL import ImageTk
    items = [r["item"] for r in csv.DictReader(open(OUT / "sample.csv"))]
    ans = load_answers()
    history = []
    root = tk.Tk(); root.title("Lighting test - blind leaf check")
    info = tk.Label(root, font=("Segoe UI", 12)); info.pack(pady=4)
    frame = tk.Frame(root); frame.pack()
    left, right = tk.Label(frame), tk.Label(frame)
    left.pack(side="left", padx=6); right.pack(side="left", padx=6)
    tk.Label(root, font=("Segoe UI", 11),
             text="Left: what the classifier saw.  Right: same leaf in context (pink outline).\n"
                  "D = diseased (clear spots / lesions / holes)   H = healthy   X = not a leaf / can't tell   "
                  "Backspace = undo   Q = quit").pack(pady=6)
    state = {}

    def fit(im, side):
        s = side / max(im.size)
        return im.resize((max(1, int(im.width * s)), max(1, int(im.height * s))), Image.LANCZOS)

    def show():
        todo = [i for i in items if i not in ans]
        if not todo:
            info.config(text=f"All {len(items)} done - close the window and run: lighting_check.py report")
            left.config(image=""); right.config(image=""); return
        it = todo[0]; state["item"] = it
        a = ImageTk.PhotoImage(fit(Image.open(OUT / "crops" / f"{it}.png"), 420))
        b = ImageTk.PhotoImage(fit(Image.open(OUT / "context" / f"{it}.jpg"), 520))
        left.config(image=a); right.config(image=b); left.img, right.img = a, b
        info.config(text=f"Leaf {it}   ({len(ans)}/{len(items)} done)")

    def key(e):
        k = e.keysym.lower()
        if k in ("d", "h", "x") and "item" in state and state["item"] not in ans:
            ans[state["item"]] = {"d": "diseased", "h": "healthy", "x": "unclear"}[k]
            history.append(state["item"]); save_answers(ans); show()
        elif k == "backspace" and history:
            ans.pop(history.pop(), None); save_answers(ans); show()
        elif k == "q":
            root.destroy()

    root.bind("<Key>", key); show(); root.mainloop()


def report():
    from scipy.stats import fisher_exact
    rows = list(csv.DictReader(open(OUT / "sample.csv")))
    ans = load_answers()
    done = [r for r in rows if r["item"] in ans]
    L = [f"LIGHTING TEST - disease classifier v2 vs hand check (blind), {len(done)}/{len(rows)} leaves answered",
         f"Plants {', '.join(PLANTS)}; {PER_GROUP} leaves per plant per visit, stratified on v2 label "
         f"(up to {MAX_DIS} v2-diseased).", ""]
    unclear = defaultdict(int)
    t = defaultdict(lambda: defaultdict(int))           # t[date][(v2, you)]
    tp = defaultdict(lambda: defaultdict(int))          # per plant
    for r in done:
        you = ans[r["item"]]
        if you == "unclear":
            unclear[r["date"]] += 1; continue
        t[r["date"]][(r["v2_label"], you)] += 1
        tp[(r["date"], r["plant"])][(r["v2_label"], you)] += 1
    cells = [("diseased", "diseased", "classifier diseased, you diseased"),
             ("diseased", "healthy", "classifier diseased, you healthy (false alarm)"),
             ("healthy", "diseased", "classifier healthy, you diseased (miss)"),
             ("healthy", "healthy", "classifier healthy, you healthy")]
    L.append(f"{'':48}" + "".join(f"{VISITS[d]:>22}" for d in VISITS))
    for a, b, name in cells:
        L.append(f"{name:48}" + "".join(f"{t[d][(a, b)]:>22}" for d in VISITS))
    L.append(f"{'excluded (not a leaf / cannot tell)':48}" + "".join(f"{unclear[d]:>22}" for d in VISITS))
    L.append("")
    fa = {}
    for d in VISITS:
        TP, FA = t[d][("diseased", "diseased")], t[d][("diseased", "healthy")]
        MI, TN = t[d][("healthy", "diseased")], t[d][("healthy", "healthy")]
        fa[d] = (FA, TP)
        L.append(f"{VISITS[d]}: false-alarm rate {FA}/{FA + TP} = {100 * FA / max(1, FA + TP):.1f}% of v2-diseased calls; "
                 f"miss rate {MI}/{MI + TN} = {100 * MI / max(1, MI + TN):.1f}% of v2-healthy calls")
    d4, d6 = list(VISITS)
    table = [[fa[d4][0], fa[d4][1]], [fa[d6][0], fa[d6][1]]]
    if all(sum(x) for x in table):
        odds, p = fisher_exact(table)
        L += ["", f"Fisher exact test (two-sided), false alarms vs correct among v2-diseased calls, 4 Aug vs 6 Aug:",
              f"  table {table}  odds ratio {odds:.2f}  p = {p:.3f}"]
    L += ["", "Per plant (v2D-youD / v2D-youH / v2H-youD / v2H-youH):"]
    for pl in PLANTS:
        L.append(f"  {pl}: " + "   ".join(
            f"{VISITS[d].split(' (')[0]} " + "/".join(str(tp[(d, pl)][(a, b)]) for a, b, _ in cells) for d in VISITS))
    L += ["", "Note: v2-diseased leaves are over-sampled (stratified), so these rates hold within each v2 label;",
          "they are not the classifier's overall field accuracy."]
    txt = "\n".join(L)
    (OUT / "report.txt").write_text(txt, encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    {"build": build, "sort": sort, "report": report}[sys.argv[1] if len(sys.argv) > 1 else "build"]()
