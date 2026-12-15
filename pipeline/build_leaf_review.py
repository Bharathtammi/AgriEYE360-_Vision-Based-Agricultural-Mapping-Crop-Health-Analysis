"""
FIELD LEAF REVIEW for the disease model (v2) - judge leaves exactly as the field run cuts them out (SAM 3 outlines).

300 leaves from agrieye_output/sam3_yolo_disease (leaves of the 120-leaf lighting check left out), shown BLIND
(no model answer), in random order:
  200 that v2 called DISEASED (not slivers), 50 that v2 called HEALTHY (not slivers), 50 SLIVERS (any v2 answer:
  checks that the sliver rule does not hide real disease).
Each card: left = what the classifier sees, right = the same leaf in the picture (pink outline).
Answers: 1 diseased (clear spots / lesions / holes)  2 healthy  3 not a leaf  4 sliver / piece of a leaf  5 can't tell

  python build_leaf_review.py           # page -> agrieye_output/leaf_review/review.html
  python build_leaf_review.py --round 2 # HARD leaves -> agrieye_output/leaf_review_2 (leaf_review_2_answers.csv):
        120 unsure (p 0.2-0.8), 60 reddish/purple, 60 shaded / sun-flecked, 60 confident diseased (p >= 0.8);
        round-1 leaves, lighting-check leaves and 'not a leaf' outlines left out
  python build_leaf_review.py report    # field scores of v2 from your answers (Downloads/leaf_review_answers.csv)
No training. The answers are the field training data for a later disease model (only after the user says "train").
"""
import argparse
import csv
import json
import random
from collections import Counter
from pathlib import Path

from PIL import Image

import pipeline as P
import lighting_check as LC

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "agrieye_output" / "sam3_yolo_disease"
POVS = ROOT / "agrieye_output" / "povs"
OUT = ROOT / "agrieye_output" / "leaf_review"
CSV_NAME = "leaf_review_answers.csv"
N_DIS, N_HEA, N_SLIV, SEED = 200, 50, 50, 13
ROUND = 1


def pool():
    done = {(r["plant"], r["date"], r["view"], r["leaf_id"])
            for r in csv.DictReader(open(ROOT / "agrieye_output" / "lighting_check" / "sample.csv"))}
    out = []
    for f in sorted(SRC.glob("*/*/*_objects.csv")):
        plant, date, stem = f.parent.parent.name, f.parent.name, f.name[: -len("_objects.csv")]
        polys = {str(o["id"]): o["polygon"] for o in json.load(open(f.with_name(f"{stem}_polygons.json")))}
        for r in csv.DictReader(open(f, newline="")):
            if r["label"] not in ("diseased", "healthy") or (plant, date, stem, r["id"]) in done or r["id"] not in polys:
                continue
            out.append(dict(plant=plant, date=date, view=stem, leaf_id=r["id"], v2=r["label"], p=float(r["p_diseased"]),
                            box=[int(r[c]) for c in ("x1", "y1", "x2", "y2")], sliver=P.is_sliver(polys[r["id"]])))
    return out


def looks(x, img, poly):
    """colour measures of the leaf: redness (mean R-G) and shade (dark share, bright-spot share)"""
    import numpy as np
    a = np.asarray(LC.masked_crop(img, poly, x["box"])).astype(float)
    m = a.sum(2) > 15
    if m.sum() < 50:
        return 0.0, 0.0
    px = a[m]; v = px.mean(1)
    return float((px[:, 0] - px[:, 1]).mean()), float(((v < 60).mean() + (v > 200).mean()) * (v.std() / 60))


def build_round2():
    rng = random.Random(SEED + 2)
    r1 = json.loads((OUT.parent / "leaf_review" / "items.json").read_text(encoding="utf-8"))
    seen = {(x["plant"], x["date"], x["view"], x["leaf_id"]) for x in r1}
    L = [x for x in pool() if (x["plant"], x["date"], x["view"], x["leaf_id"]) not in seen
         and (x["box"][2] - x["box"][0]) >= 40 and (x["box"][3] - x["box"][1]) >= 40]
    imgs, polys = {}, {}
    for x in L:
        key = (x["plant"], x["date"], x["view"])
        if key not in imgs:
            imgs[key] = Image.open(POVS / x["plant"] / x["date"] / f"{x['view']}.jpg").convert("RGB")
            polys[key] = {str(o["id"]): o["polygon"] for o in json.load(open(SRC / x["plant"] / x["date"] / f"{x['view']}_polygons.json"))}
        x["red"], x["shade"] = looks(x, imgs[key], polys[key][x["leaf_id"]])
    take, items = set(), []
    def add(cands, n, g):
        cands = [x for x in cands if id(x) not in take]
        for x in cands[:n]:
            take.add(id(x)); items.append(dict(x, group=g))
    unsure = [x for x in L if 0.2 <= x["p"] < 0.8]; rng.shuffle(unsure); add(unsure, 120, "unsure")
    add(sorted(L, key=lambda x: -x["red"]), 60, "reddish")
    add(sorted(L, key=lambda x: -x["shade"]), 60, "shaded")
    conf = [x for x in L if x["p"] >= 0.8]; rng.shuffle(conf); add(conf, 60, "confident_diseased")
    print(f"pool {len(L)} leaves -> {len(items)} cards", Counter(x["group"] for x in items))
    return items, imgs, polys


def build():
    if ROUND > 1:
        items, imgs, polys = build_round2()
        rng = random.Random(SEED + 3); rng.shuffle(items)
        return finish(items, imgs, polys)
    rng = random.Random(SEED)
    L = pool()
    dis = [x for x in L if x["v2"] == "diseased" and not x["sliver"]]
    hea = [x for x in L if x["v2"] == "healthy" and not x["sliver"]]
    sli = [x for x in L if x["sliver"]]
    print(f"field leaves: {len(L)} (v2 diseased {len(dis)}, healthy {len(hea)}, slivers {len(sli)})")
    items = rng.sample(dis, min(N_DIS, len(dis))) + rng.sample(hea, min(N_HEA, len(hea))) + rng.sample(sli, min(N_SLIV, len(sli)))
    for x in items:
        x["group"] = "sliver" if x["sliver"] else x["v2"]
    rng.shuffle(items)
    return finish(items, {}, {})


def finish(items, imgs, polys):
    (OUT / "crops").mkdir(parents=True, exist_ok=True); (OUT / "context").mkdir(exist_ok=True)
    for i, x in enumerate(items):
        key = (x["plant"], x["date"], x["view"])
        if key not in imgs:
            imgs[key] = Image.open(POVS / x["plant"] / x["date"] / f"{x['view']}.jpg").convert("RGB")
            polys[key] = {str(o["id"]): o["polygon"] for o in json.load(open(SRC / x["plant"] / x["date"] / f"{x['view']}_polygons.json"))}
        img, poly = imgs[key], polys[key][x["leaf_id"]]
        a = LC.masked_crop(img, poly, x["box"]); a.thumbnail((300, 300)); a.save(OUT / "crops" / f"{i}.png")
        c = LC.context_crop(img, poly, x["box"]); c.thumbnail((380, 380)); c.save(OUT / "context" / f"{i}.jpg", quality=88)
    (OUT / "items.json").write_text(json.dumps(items), encoding="utf-8")
    (OUT / "review.html").write_text(PAGE.replace("__N__", str(len(items))).replace("leaf_review_v1", f"{OUT.name}_v1")
                                     .replace("leaf_review_answers.csv", CSV_NAME), encoding="utf-8")
    print(Counter(x["group"] for x in items), "->", OUT / "review.html")


def report():
    items = json.loads((OUT / "items.json").read_text(encoding="utf-8"))
    src = OUT / "answers.csv" if (OUT / "answers.csv").exists() else Path.home() / "Downloads" / CSV_NAME
    ans = {int(r["id"]): r["answer"] for r in csv.DictReader(open(src, encoding="utf-8"))}
    for g in sorted({x["group"] for x in items}):
        c = Counter(ans.get(i, "skip") for i, x in enumerate(items) if x["group"] == g)
        print(f"v2 {g:<9}", dict(c))
    dis = [ans.get(i) for i, x in enumerate(items) if x["group"] == "diseased" and ans.get(i) in ("diseased", "healthy")]
    hea = [ans.get(i) for i, x in enumerate(items) if x["group"] == "healthy" and ans.get(i) in ("diseased", "healthy")]
    if dis:
        print(f"v2 'diseased' calls that are diseased: {dis.count('diseased')}/{len(dis)} = {100 * dis.count('diseased') / len(dis):.0f}%")
    if hea:
        print(f"v2 'healthy' calls that are diseased (missed): {hea.count('diseased')}/{len(hea)}")


PAGE = r"""<!doctype html><html><head><meta charset="utf-8"><title>Field leaf review</title>
<style>body{font-family:Arial,sans-serif;margin:16px;background:#f4f4f4}h1{font-size:20px}
.top{position:sticky;top:0;background:#f4f4f4;padding:8px 0;z-index:2}.grid{display:flex;flex-wrap:wrap;gap:12px}
.card{background:#fff;border-radius:8px;padding:8px;width:700px;box-shadow:0 1px 3px #0003}
.pics{display:flex;gap:8px;align-items:center}.pics img{max-width:340px;max-height:340px;background:#000}
button{margin:2px;padding:6px 10px;border:1px solid #999;border-radius:5px;background:#fff;cursor:pointer}
button.on{background:#2a6fdb;color:#fff;border-color:#2a6fdb}.done{opacity:.55}</style></head><body>
<div class="top"><h1>Field leaves: is this leaf DISEASED? (the model's answer is hidden)</h1>
<div>Left = what the disease model sees. Right = the same leaf in the picture (pink outline).<br>
<b>1 diseased</b> (clear spots, lesions or holes) &nbsp; <b>2 healthy</b> &nbsp; <b>3 not a leaf</b> &nbsp;
<b>4 sliver / piece</b> (leaf seen edge-on or only a thin piece) &nbsp; <b>5 can't tell</b>. Click a card, then press 1-5.</div>
<div><button onclick="dl()"><b>Download answers</b></button> <span id="cnt"></span></div></div>
<div class="grid" id="g"></div>
<script>
const N=__N__, KEY="leaf_review_v1", OPTS=[["diseased","1 diseased"],["healthy","2 healthy"],["not_leaf","3 not a leaf"],["sliver","4 sliver / piece"],["unclear","5 can't tell"]];
let A={};try{A=JSON.parse(localStorage.getItem(KEY)||"{}")}catch(e){}
function save(){try{localStorage.setItem(KEY,JSON.stringify(A))}catch(e){};document.getElementById("cnt").textContent=Object.keys(A).length+" / "+N+" answered"}
function set(i,v){A[i]=v;save();draw(i)}
function draw(i){const c=document.getElementById("c"+i);c.querySelectorAll("button").forEach(b=>b.className=(A[i]&&b.dataset.v==A[i])?"on":"");c.className="card"+(A[i]?" done":"")}
let cur=0;
for(let i=0;i<N;i++){const d=document.createElement("div");d.id="c"+i;d.className="card";d.onclick=()=>cur=i;
d.innerHTML=`<div><b>#${i+1}</b></div><div class="pics"><img loading="lazy" src="crops/${i}.png"><img loading="lazy" src="context/${i}.jpg"></div>`+
OPTS.map(o=>`<button data-v="${o[0]}" onclick="set(${i},'${o[0]}')">${o[1]}</button>`).join("");
document.getElementById("g").appendChild(d);draw(i)}
document.addEventListener("keydown",e=>{const k="12345".indexOf(e.key);if(k>=0){set(cur,OPTS[k][0]);cur=Math.min(cur+1,N-1);document.getElementById("c"+cur).scrollIntoView({block:"center"})}});
function dl(){const rows=[["id","answer"]];for(let i=0;i<N;i++)rows.push([i,A[i]||"skip"]);
const b=new Blob([rows.map(r=>r.join(",")).join("\n")],{type:"text/csv"});const a=document.createElement("a");
a.href=URL.createObjectURL(b);a.download="leaf_review_answers.csv";a.click()}
save();
</script></body></html>"""


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", nargs="?", default="build", choices=["build", "report"])
    ap.add_argument("--round", type=int, default=1)
    a = ap.parse_args()
    if a.round > 1:
        ROUND, OUT, CSV_NAME = a.round, OUT.parent / f"leaf_review_{a.round}", f"leaf_review_{a.round}_answers.csv"
    report() if a.cmd == "report" else build()
