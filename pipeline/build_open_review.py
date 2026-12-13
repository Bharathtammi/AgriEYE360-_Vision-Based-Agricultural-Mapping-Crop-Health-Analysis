"""
OPEN-BOLL REVIEW on the data_native TRAIN + VALID pictures (test is never touched) - more / cleaner open-boll labels.

The active boll detector (boll_det, YOLO11n, 3x3 grid) suggests:
  missed  : an OPEN boll where the labels have nothing (no box of any class overlapping)
  closed? : an OPEN boll where the label says CLOSED (one of the two is wrong)
You answer each card: open / closed / not a boll / skip.

  python build_open_review.py            # predictions (cached) + review page
  python build_open_review.py write      # put your answers into the labels (backup first)

Page   : agrieye_output/boll_review/open_native/review.html
Answers: 'Download answers' saves boll_open_native_answers.csv in your Downloads folder (write reads it from there).
No training.
"""
import argparse
import csv
import json
import shutil
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image

import train_visit as T
import eval_roboflow_detect as E

ROOT = Path(__file__).resolve().parent
V = T.HOME / "data_native"
MODEL = T.HOME / "boll_det" / "weights" / "best.pt"
OUT = ROOT / "agrieye_output" / "boll_review" / "open_native"
SPLITS = ("train", "valid")
CONF = 0.15          # open-boll suggestions from this confidence
MIN_PX = 16          # smaller boxes (1440 frame) are not worth a card
GREY = 114           # hidden bolls are greyed out with this colour in train/valid


def predictions():
    f = OUT / "predictions.json"
    if f.exists():
        return json.loads(f.read_text(encoding="utf-8"))
    from ultralytics import YOLO
    m = YOLO(str(MODEL)); out = {}
    files = [(s, p) for s in SPLITS for p in sorted((V / s / "images").glob("*.jpg"))]
    for i, (s, p) in enumerate(files, 1):
        out[f"{s}/{p.name}"] = [[c, round(sc, 3), [round(v, 1) for v in b]] for c, sc, b in T.detect(m, MODEL, p, 0.05)]
        if i % 10 == 0:
            print(f"  {i}/{len(files)} pictures", flush=True)
            f.write_text(json.dumps(out), encoding="utf-8")
    f.write_text(json.dumps(out), encoding="utf-8")
    return out


def greyed(im, box, k):
    x1, y1, x2, y2 = [int(v * k) for v in box]
    a = np.asarray(im.crop((x1, y1, max(x1 + 1, x2), max(y1 + 1, y2))).convert("RGB")).astype(int)
    return (np.abs(a - GREY).max(axis=2) <= 3).mean() > 0.3


def build():
    OUT.mkdir(parents=True, exist_ok=True)
    preds = predictions()
    items = []
    for key, ps in preds.items():
        s, name = key.split("/")
        img = V / s / "images" / name
        g = E.ground_truth(V / s / "labels" / f"{Path(name).stem}.txt", 1440, 1440)
        im = Image.open(img); k = im.width / 1440
        for c, sc, b in ps:
            if c != 0 or sc < CONF or max(b[2] - b[0], b[3] - b[1]) < MIN_PX:
                continue
            best = max([(E.iou(b, gb), gc) for gc, gb in g], default=(0, None))
            if best[0] >= 0.3 and best[1] == 0:
                continue                                   # already labelled open
            if best[0] >= 0.3 and best[1] == 1:
                if sc < 0.4:
                    continue                               # weak disagreement: not worth a card
                why = f"labelled CLOSED, model says open {100 * sc:.0f}%"
            elif best[0] > 0.05:
                continue                                   # half-overlaps a label: probably the same boll
            else:
                why = f"no label here, model says open {100 * sc:.0f}%"
            if greyed(im, b, k):
                continue                                   # a greyed-out (hidden) boll
            items.append(dict(split=s, view=name, box=b, conf=sc, why=why,
                              guess="open_boll", old="closed_boll" if "CLOSED" in why else ""))
    items.sort(key=lambda x: -x["conf"])
    (OUT / "crops").mkdir(exist_ok=True)
    for i, x in enumerate(items):
        im = Image.open(V / x["split"] / "images" / x["view"]).convert("RGB"); k = im.width / 1440
        x1, y1, x2, y2 = [v * k for v in x["box"]]
        w, h = x2 - x1, y2 - y1; r = max(w, h) * 1.5 + 40
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        box = (int(max(0, cx - r)), int(max(0, cy - r)), int(min(im.width, cx + r)), int(min(im.height, cy + r)))
        cr = im.crop(box)
        from PIL import ImageDraw
        ImageDraw.Draw(cr).rectangle((x1 - box[0], y1 - box[1], x2 - box[0], y2 - box[1]), outline=(255, 230, 0), width=3)
        cr.thumbnail((420, 420)); cr.save(OUT / "crops" / f"{i}.jpg", quality=88)
    (OUT / "items.json").write_text(json.dumps(items), encoding="utf-8")
    (OUT / "review.html").write_text(PAGE.replace("__ITEMS__", json.dumps(
        [dict(view=x["view"], split=x["split"], why=x["why"], guess=x["guess"]) for x in items])), encoding="utf-8")
    n_m = sum("no label" in x["why"] for x in items)
    print(f"{len(items)} cards: {n_m} missed open bolls, {len(items) - n_m} labelled closed but model says open")
    print(f"Open in your browser: {OUT / 'review.html'}")


def write():
    f = OUT / "answers.csv"
    src = Path.home() / "Downloads" / "boll_open_native_answers.csv"
    if src.exists() and (not f.exists() or src.stat().st_mtime > f.stat().st_mtime):
        shutil.copy2(src, f)
    if not f.exists():
        raise SystemExit(f"No answers yet: save them with 'Download answers' (-> {src})")
    items = json.loads((OUT / "items.json").read_text(encoding="utf-8"))
    ans = {int(r["id"]): r["answer"] for r in csv.DictReader(open(f, encoding="utf-8"))}
    stamp = f"{datetime.now():%Y%m%d_%H%M%S}"
    for s in SPLITS:
        shutil.copytree(V / s / "labels", V / s / f"labels_before_open_review_{stamp}")
    n = dict(added_open=0, added_closed=0, closed_to_open=0, kept=0)
    for i, x in enumerate(items):
        a = ans.get(i, "skip")
        if a not in ("open_boll", "closed_boll"):
            continue
        lf = V / x["split"] / "labels" / f"{Path(x['view']).stem}.txt"
        lines = [l for l in lf.read_text().splitlines() if l.strip()] if lf.exists() else []
        x1, y1, x2, y2 = x["box"]
        c = 0 if a == "open_boll" else 1
        new = f"{c} {(x1 + x2) / 2880:.5f} {(y1 + y2) / 2880:.5f} {(x2 - x1) / 1440:.5f} {(y2 - y1) / 1440:.5f}"
        if x["old"]:                                         # a closed label overlaps: relabel it
            g = E.ground_truth(lf, 1440, 1440)
            j = max(range(len(g)), key=lambda j: E.iou(x["box"], g[j][1]) if g[j][0] == 1 else -1)
            if a == "open_boll":
                p = lines[j].split(); p[0] = "0"; lines[j] = " ".join(p); n["closed_to_open"] += 1
            else:
                n["kept"] += 1
        else:
            lines.append(new); n["added_open" if c == 0 else "added_closed"] += 1
        lf.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(n, f"| backups: labels_before_open_review_{stamp} in train/ and valid/")


PAGE = r"""<!doctype html><html><head><meta charset="utf-8"><title>Open-boll review</title>
<style>body{font-family:Arial,sans-serif;margin:16px;background:#f4f4f4}h1{font-size:20px}
.top{position:sticky;top:0;background:#f4f4f4;padding:8px 0;z-index:2}
.grid{display:flex;flex-wrap:wrap;gap:12px}.card{background:#fff;border-radius:8px;padding:8px;width:440px;box-shadow:0 1px 3px #0003}
.card img{width:420px;height:auto;display:block;margin:auto}.why{font-size:13px;color:#444;margin:6px 0}
button{margin:2px;padding:6px 10px;border:1px solid #999;border-radius:5px;background:#fff;cursor:pointer}
button.on{background:#2a6fdb;color:#fff;border-color:#2a6fdb}.done{opacity:.55}</style></head><body>
<div class="top"><h1>Open-boll review: is the boll in the YELLOW box open, closed, or not a boll?</h1>
<div>Open = white cotton fibre visible. The model's guess is pre-selected - change it if wrong. Keys: on a card click, then 1 open, 2 closed, 3 not a boll, 4 skip.
Answers are kept in this browser; press <b>Download answers</b> when done (or to save progress).</div>
<div><button onclick="dl()"><b>Download answers</b></button> <span id="cnt"></span></div></div>
<div class="grid" id="g"></div>
<script>
const ITEMS=__ITEMS__, KEY="open_native_review_v1", OPTS=[["open_boll","open"],["closed_boll","closed"],["not_boll","not a boll"],["skip","skip"]];
let A={};try{A=JSON.parse(localStorage.getItem(KEY)||"{}")}catch(e){}
const ans=i=>A[i]||ITEMS[i].guess;
function save(){try{localStorage.setItem(KEY,JSON.stringify(A))}catch(e){};document.getElementById("cnt").textContent=Object.keys(A).length+" / "+ITEMS.length+" answered"}
function set(i,v){A[i]=v;save();draw(i)}
function draw(i){const c=document.getElementById("c"+i);c.querySelectorAll("button").forEach(b=>b.className=b.dataset.v==ans(i)?"on":"");c.className="card"+(A[i]?" done":"")}
let cur=0;
ITEMS.forEach((x,i)=>{const d=document.createElement("div");d.id="c"+i;d.className="card";d.onclick=()=>cur=i;
d.innerHTML=`<div><b>#${i+1}</b> ${x.split} / ${x.view}</div><img loading="lazy" src="crops/${i}.jpg"><div class="why">${x.why}</div>`+
OPTS.map(o=>`<button data-v="${o[0]}" onclick="set(${i},'${o[0]}')">${o[1]}</button>`).join("");
document.getElementById("g").appendChild(d);draw(i)});
document.addEventListener("keydown",e=>{const k="1234".indexOf(e.key);if(k>=0){set(cur,OPTS[k][0]);cur=Math.min(cur+1,ITEMS.length-1);document.getElementById("c"+cur).scrollIntoView({block:"center"})}});
function dl(){const rows=[["id","view","answer"]].concat(ITEMS.map((x,i)=>[i,x.view,ans(i)]));
const b=new Blob([rows.map(r=>r.join(",")).join("\n")],{type:"text/csv"});const a=document.createElement("a");
a.href=URL.createObjectURL(b);a.download="boll_open_native_answers.csv";a.click()}
save();
</script></body></html>"""


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", nargs="?", default="build", choices=["build", "write"])
    a = ap.parse_args()
    write() if a.cmd == "write" else build()
