"""
MISSED-BOLL REVIEW on the data_native TEST pictures (judge the boll, not the model).

Every CLEAR hand-labelled boll (>= 24 px, not in an ignore zone) that the active detector (YOLO11n, 3x3 grid,
cut-off 0.25) does not find (strict: same class, overlap >= 0.5) gets a card:
  clear   : a boll a person can clearly see                -> stays (a real model miss)
  unclear : hidden / blurred / cut off / can't tell         -> moved to the ignore zones (counts neither way)
  not_boll: the label is wrong (leaf, flower, nothing)      -> deleted
  skip    : no change

  python build_missed_test_review.py          # review page
  python build_missed_test_review.py write    # apply answers (test labels + ignore backed up first)
  python build_missed_test_review.py --near [write]   # only NEAR bolls >= 90 px, test + valid -> boll_review/missed_near

Page   : agrieye_output/boll_review/missed_test/review.html
Answers: 'Download answers' saves boll_missed_test_answers.csv in Downloads.
No training.
"""
import argparse
import csv
import json
import shutil
from datetime import datetime
from pathlib import Path

from PIL import Image, ImageDraw

import train_visit as T
import eval_roboflow_detect as E

ROOT = Path(__file__).resolve().parent
V = T.HOME / "data_native"
TEST = V / "test"
OUT = ROOT / "agrieye_output" / "boll_review" / "missed_test"
CONF, MIN_PX = 0.25, 24
CSV_NAME = "boll_missed_test_answers.csv"
SPLITS = ("test",)
NEAR = False        # --near: only NEAR bolls (>= 90 px, the agrieye.py counting rule), test + valid


def set_near():
    global OUT, MIN_PX, CSV_NAME, SPLITS, NEAR
    OUT = ROOT / "agrieye_output" / "boll_review" / "missed_near"
    MIN_PX, CSV_NAME, SPLITS, NEAR = 90, "boll_missed_near_answers.csv", ("test", "valid"), True


def side(b):
    return max(b[2] - b[0], b[3] - b[1])


def build():
    OUT.mkdir(parents=True, exist_ok=True); (OUT / "crops").mkdir(exist_ok=True)
    items = []
    for sp in SPLITS:
      D = V / sp
      P = T.predict(V / "runs" / "y11", D / "images", 800, False, False, 3)
      for img in sorted((D / "images").glob("*.jpg")):
        g = E.ground_truth(D / "labels" / f"{img.stem}.txt", 1440, 1440)
        sure = sorted([x for x in P.get(img.stem, []) if x[1] >= CONF and (not NEAR or side(x[2]) >= MIN_PX)], key=lambda x: -x[1])
        clear = [j for j, (c, b) in enumerate(g) if side(b) >= MIN_PX]
        used = set()
        for c, s, b in sure:
            if NEAR:     # counting rule: box centre inside the boll
                cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
                cand = [(1, j) for j in clear if j not in used and g[j][0] == c
                        and g[j][1][0] <= cx <= g[j][1][2] and g[j][1][1] <= cy <= g[j][1][3]]
            else:
                cand = [(E.iou(b, g[j][1]), j) for j in clear if j not in used and g[j][0] == c]
                cand = [x for x in cand if x[0] >= 0.5]
            if cand:
                used.add(max(cand)[1])
        for j in clear:
            if j in used:
                continue
            c, b = g[j]
            near = max([sc for pc, sc, pb in P.get(img.stem, []) if E.iou(b, pb) >= 0.3] + [0])
            why = f"model's best guess here {100 * near:.0f}%" if near else "model sees nothing here"
            items.append(dict(split=sp, view=img.name, line=j, cls=c, box=list(b), why=why,
                              fair=not img.stem.startswith("P01_2026-07-31")))
    for i, x in enumerate(items):
        im = Image.open(V / x["split"] / "images" / x["view"]).convert("RGB"); k = im.width / 1440
        x1, y1, x2, y2 = [v * k for v in x["box"]]
        r = side((x1, y1, x2, y2)) * 1.6 + 40 * k; cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        fr = (int(max(0, cx - r)), int(max(0, cy - r)), int(min(im.width, cx + r)), int(min(im.height, cy + r)))
        cr = im.crop(fr)
        ImageDraw.Draw(cr).rectangle((x1 - fr[0], y1 - fr[1], x2 - fr[0], y2 - fr[1]), outline=(255, 230, 0), width=max(3, int(2 * k)))
        cr.thumbnail((420, 420)); cr.save(OUT / "crops" / f"{i}.jpg", quality=88)
    (OUT / "items.json").write_text(json.dumps(items), encoding="utf-8")
    (OUT / "review.html").write_text(PAGE.replace("__ITEMS__", json.dumps(
        [dict(view=x["split"] + "/" + x["view"], why=("OPEN" if x["cls"] == 0 else "CLOSED") + " boll - " + x["why"]) for x in items])
    ).replace("__CSV__", CSV_NAME).replace("__KEY__", OUT.name + "_review_v1"), encoding="utf-8")
    print(f"{len(items)} missed bolls ({sum(x['fair'] for x in items)} on the fair 12 pictures; "
          f"open {sum(x['cls'] == 0 for x in items)}, closed {sum(x['cls'] == 1 for x in items)})")
    print(f"Open in your browser: {OUT / 'review.html'}")


def write():
    f = OUT / "answers.csv"
    src = Path.home() / "Downloads" / CSV_NAME
    if src.exists() and (not f.exists() or src.stat().st_mtime > f.stat().st_mtime):
        shutil.copy2(src, f)
    if not f.exists():
        raise SystemExit(f"No answers yet: save them with 'Download answers' (-> {src})")
    items = json.loads((OUT / "items.json").read_text(encoding="utf-8"))
    ans = {int(r["id"]): r["answer"] for r in csv.DictReader(open(f, encoding="utf-8"))}
    stamp = f"{datetime.now():%Y%m%d_%H%M%S}"
    for sp in {x.get("split", "test") for x in items}:
        (V / sp / "ignore").mkdir(exist_ok=True)
        shutil.copytree(V / sp / "labels", V / sp / f"labels_before_missed_review_{stamp}")
        shutil.copytree(V / sp / "ignore", V / sp / f"ignore_before_missed_review_{stamp}")
    by = {}
    for i, x in enumerate(items):
        if ans.get(i) in ("unclear", "not_boll"):
            by.setdefault((x.get("split", "test"), x["view"]), []).append((x, ans[i]))
    n = dict(to_ignore=0, deleted=0)
    for (sp, view), xs in by.items():
        lf = V / sp / "labels" / f"{Path(view).stem}.txt"; igf = V / sp / "ignore" / lf.name
        lines = [l for l in lf.read_text().splitlines() if l.strip()]
        ig = [l for l in igf.read_text().splitlines() if l.strip()] if igf.exists() else []
        g = E.ground_truth(lf, 1440, 1440)
        drop = set()
        for x, a in xs:                                   # find the boll by its box (safe to run write again)
            j = next((j for j, (c, b) in enumerate(g) if c == x["cls"] and E.iou(b, x["box"]) > 0.98 and j not in drop), None)
            if j is None:
                n["already_done"] = n.get("already_done", 0) + 1
                continue
            drop.add(j)
            if a == "unclear":
                ig.append(lines[j]); n["to_ignore"] += 1
            else:
                n["deleted"] += 1
        lf.write_text("\n".join(l for j, l in enumerate(lines) if j not in drop) + "\n", encoding="utf-8")
        if ig:
            igf.write_text("\n".join(ig) + "\n", encoding="utf-8")
    print(n, f"| backups: labels_before_missed_review_{stamp}, ignore_before_missed_review_{stamp} in each split")


PAGE = r"""<!doctype html><html><head><meta charset="utf-8"><title>Missed-boll review (test)</title>
<style>body{font-family:Arial,sans-serif;margin:16px;background:#f4f4f4}h1{font-size:20px}
.top{position:sticky;top:0;background:#f4f4f4;padding:8px 0;z-index:2}
.grid{display:flex;flex-wrap:wrap;gap:12px}.card{background:#fff;border-radius:8px;padding:8px;width:440px;box-shadow:0 1px 3px #0003}
.card img{width:420px;height:auto;display:block;margin:auto}.why{font-size:13px;color:#444;margin:6px 0}
button{margin:2px;padding:6px 10px;border:1px solid #999;border-radius:5px;background:#fff;cursor:pointer}
button.on{background:#2a6fdb;color:#fff;border-color:#2a6fdb}.done{opacity:.55}</style></head><body>
<div class="top"><h1>Missed bolls (test): judge the BOLL in the YELLOW box, not the model</h1>
<div><b>clear</b> = you can clearly see it is a boll (stays, counts as a model miss) &nbsp;|&nbsp;
<b>unclear</b> = hidden, blurred, cut off, can't tell (moved to ignore zones) &nbsp;|&nbsp; <b>not a boll</b> = wrong label (deleted).
Keys: click a card, then 1 clear, 2 unclear, 3 not a boll, 4 skip. Nothing pre-selected (unanswered = skip).</div>
<div><button onclick="dl()"><b>Download answers</b></button> <span id="cnt"></span></div></div>
<div class="grid" id="g"></div>
<script>
const ITEMS=__ITEMS__, KEY="__KEY__", OPTS=[["clear","clear"],["unclear","unclear"],["not_boll","not a boll"],["skip","skip"]];
let A={};try{A=JSON.parse(localStorage.getItem(KEY)||"{}")}catch(e){}
function save(){try{localStorage.setItem(KEY,JSON.stringify(A))}catch(e){};document.getElementById("cnt").textContent=Object.keys(A).length+" / "+ITEMS.length+" answered"}
function set(i,v){A[i]=v;save();draw(i)}
function draw(i){const c=document.getElementById("c"+i);c.querySelectorAll("button").forEach(b=>b.className=(A[i]&&b.dataset.v==A[i])?"on":"");c.className="card"+(A[i]?" done":"")}
let cur=0;
ITEMS.forEach((x,i)=>{const d=document.createElement("div");d.id="c"+i;d.className="card";d.onclick=()=>cur=i;
d.innerHTML=`<div><b>#${i+1}</b> ${x.view}</div><img loading="lazy" src="crops/${i}.jpg"><div class="why">${x.why}</div>`+
OPTS.map(o=>`<button data-v="${o[0]}" onclick="set(${i},'${o[0]}')">${o[1]}</button>`).join("");
document.getElementById("g").appendChild(d);draw(i)});
document.addEventListener("keydown",e=>{const k="1234".indexOf(e.key);if(k>=0){set(cur,OPTS[k][0]);cur=Math.min(cur+1,ITEMS.length-1);document.getElementById("c"+cur).scrollIntoView({block:"center"})}});
function dl(){const rows=[["id","view","answer"]].concat(ITEMS.map((x,i)=>[i,x.view,A[i]||"skip"]));
const b=new Blob([rows.map(r=>r.join(",")).join("\n")],{type:"text/csv"});const a=document.createElement("a");
a.href=URL.createObjectURL(b);a.download="__CSV__";a.click()}
save();
</script></body></html>"""


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", nargs="?", default="build", choices=["build", "write"])
    ap.add_argument("--near", action="store_true", help="only near bolls >= 90 px (counting rule), test + valid")
    a = ap.parse_args()
    if a.near:
        set_near()
    write() if a.cmd == "write" else build()
