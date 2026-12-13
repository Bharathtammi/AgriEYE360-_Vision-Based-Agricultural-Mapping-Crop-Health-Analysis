"""
OVERLAP REVIEW: groups of overlapping hand boxes of the same class (one box covering >= half of another) that the
low-confidence review left (two cards on one boll, or a new box inside an old box that held several bolls).

Every box of the group is drawn and numbered. Answer per group:
  1 one   : it is ONE boll           -> the group becomes one box around all of them
  2 apart : separate bolls           -> big boxes that hold 2+ other boxes of the group are removed, the rest stay
  3 keep  : leave as it is
  unanswered = skip

  python build_overlap_review.py          # page
  python build_overlap_review.py write    # apply (labels backed up first)
Page: agrieye_output/boll_review/overlap/review.html, answers boll_overlap_answers.csv. No training.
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
OUT = ROOT / "agrieye_output" / "boll_review" / "overlap"
CSV_NAME = "boll_overlap_answers.csv"
BEFORE = "labels_before_lowconf_20261213_143838"          # labels before the low-confidence review
N = {0: "OPEN", 1: "CLOSED"}


def area(b):
    return max(0, b[2] - b[0]) * max(0, b[3] - b[1])


def inter(a, b):
    return max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))


def linked(a, b):
    return inter(a, b) >= 0.5 * min(area(a), area(b))


def groups_of(g, new):
    """connected groups (same class, linked) that contain at least one box added by the low-confidence review"""
    seen, out = set(), []
    for i in range(len(g)):
        if i in seen:
            continue
        G, todo = set(), [i]
        while todo:
            k = todo.pop()
            if k in G:
                continue
            G.add(k)
            todo += [j for j in range(len(g)) if j not in G and g[j][0] == g[k][0] and linked(g[j][1], g[k][1])]
        seen |= G
        if len(G) >= 2 and G & new:
            out.append(sorted(G))
    return out


def build():
    OUT.mkdir(parents=True, exist_ok=True); (OUT / "crops").mkdir(exist_ok=True)
    items = []
    for s in ("train", "valid", "test"):
        for f in sorted((V / s / "labels").glob("*.txt")):
            ob = V / s / BEFORE / f.name
            old = E.ground_truth(ob, 1440, 1440) if ob.exists() else []
            g = E.ground_truth(f, 1440, 1440)
            new = {k for k, (c, b) in enumerate(g) if not any(E.iou(b, o) > 0.98 for _, o in old)}
            for G in groups_of(g, new):
                items.append(dict(split=s, view=f.stem + ".jpg", cls=g[G[0]][0], boxes=[list(g[k][1]) for k in G],
                                  why=f"{N[g[G[0]][0]]}: {len(G)} overlapping hand boxes"))
    cols = [(255, 40, 40), (255, 160, 0), (190, 0, 255), (0, 200, 255), (255, 0, 160), (120, 255, 0)]
    for i, x in enumerate(items):
        im = Image.open(V / x["split"] / "images" / x["view"]).convert("RGB"); k = im.width / 1440
        u = [min(b[0] for b in x["boxes"]), min(b[1] for b in x["boxes"]), max(b[2] for b in x["boxes"]), max(b[3] for b in x["boxes"])]
        r = (max(u[2] - u[0], u[3] - u[1]) * 0.8 + 40) * k; cx, cy = (u[0] + u[2]) / 2 * k, (u[1] + u[3]) / 2 * k
        fr = (int(max(0, cx - r)), int(max(0, cy - r)), int(min(im.width, cx + r)), int(min(im.height, cy + r)))
        clean = im.crop(fr); cr = clean.copy(); d = ImageDraw.Draw(cr); w = max(3, int(2 * k))
        for n, b in enumerate(x["boxes"]):
            z = [b[0] * k - fr[0], b[1] * k - fr[1], b[2] * k - fr[0], b[3] * k - fr[1]]
            d.rectangle(z, outline=cols[n % 6], width=w); d.text((z[0] + 4, z[1] + 2), str(n + 1), fill=cols[n % 6])
        clean.thumbnail((330, 330)); cr.thumbnail((330, 330))
        S = Image.new("RGB", (clean.width * 2 + 8, clean.height), "white"); S.paste(clean, (0, 0)); S.paste(cr, (clean.width + 8, 0))
        S.save(OUT / "crops" / f"{i}.jpg", quality=88)
    (OUT / "items.json").write_text(json.dumps(items), encoding="utf-8")
    (OUT / "review.html").write_text(PAGE.replace("__ITEMS__", json.dumps(
        [dict(view=x["split"] + "/" + x["view"], why=x["why"]) for x in items])), encoding="utf-8")
    print(len(items), "groups:", {s: sum(x["split"] == s for x in items) for s in ("train", "valid", "test")})
    print("Open in your browser:", OUT / "review.html")


def write():
    f = OUT / "answers.csv"; src = Path.home() / "Downloads" / CSV_NAME
    if src.exists() and (not f.exists() or src.stat().st_mtime > f.stat().st_mtime):
        shutil.copy2(src, f)
    if not f.exists():
        raise SystemExit(f"No answers yet (-> {src})")
    items = json.loads((OUT / "items.json").read_text(encoding="utf-8"))
    ans = {int(r["id"]): r["answer"] for r in csv.DictReader(open(f, encoding="utf-8"))}
    stamp = f"{datetime.now():%Y%m%d_%H%M%S}"
    for s in ("train", "valid", "test"):
        shutil.copytree(V / s / "labels", V / s / f"labels_before_overlap_{stamp}")
    n = dict(one=0, apart=0, removed=0)
    for i, x in enumerate(items):
        a = ans.get(i)
        if a not in ("one", "apart"):
            continue
        lf = V / x["split"] / "labels" / (Path(x["view"]).stem + ".txt")
        lines = [l for l in lf.read_text().splitlines() if l.strip()]; g = E.ground_truth(lf, 1440, 1440)
        idx = [next((j for j, (c, b) in enumerate(g) if c == x["cls"] and E.iou(b, xb) > 0.98), None) for xb in x["boxes"]]
        idx = [j for j in idx if j is not None]
        if a == "one":
            bs = [g[j][1] for j in idx]
            u = [min(b[0] for b in bs), min(b[1] for b in bs), max(b[2] for b in bs), max(b[3] for b in bs)]
            drop = set(idx)
            add = [f"{x['cls']} {(u[0] + u[2]) / 2880:.6f} {(u[1] + u[3]) / 2880:.6f} {(u[2] - u[0]) / 1440:.6f} {(u[3] - u[1]) / 1440:.6f}"]
        else:
            drop = {j for j in idx if sum(1 for k in idx if k != j and inter(g[k][1], g[j][1]) >= 0.5 * area(g[k][1])) >= 2}
            add = []
        n[a] += 1; n["removed"] += len(drop)
        lf.write_text("\n".join([l for j, l in enumerate(lines) if j not in drop] + add) + "\n", encoding="utf-8")
    print(n, f"| backup: labels_before_overlap_{stamp} in each split")


PAGE = r"""<!doctype html><html><head><meta charset="utf-8"><title>Overlapping boxes</title>
<style>body{font-family:Arial,sans-serif;margin:16px;background:#f4f4f4}h1{font-size:20px}
.top{position:sticky;top:0;background:#f4f4f4;padding:8px 0;z-index:2}.grid{display:flex;flex-wrap:wrap;gap:12px}
.card{background:#fff;border-radius:8px;padding:8px;width:690px;box-shadow:0 1px 3px #0003}.card img{max-width:676px;display:block;margin:auto}
.why{font-size:13px;color:#444;margin:6px 0}button{margin:2px;padding:6px 10px;border:1px solid #999;border-radius:5px;background:#fff;cursor:pointer}
button.on{background:#2a6fdb;color:#fff;border-color:#2a6fdb}.done{opacity:.55}</style></head><body>
<div class="top"><h1>Overlapping hand boxes: one boll or separate bolls?</h1>
<div>Left = picture, right = the numbered boxes. <b>1 one boll</b> (they become one box around all) &nbsp;|&nbsp;
<b>2 separate bolls</b> (the big box around several is removed, the others stay) &nbsp;|&nbsp; <b>3 keep as it is</b>. Unanswered = skip.</div>
<div><button onclick="dl()"><b>Download answers</b></button> <span id="cnt"></span></div></div>
<div class="grid" id="g"></div>
<script>
const ITEMS=__ITEMS__, KEY="overlap_review_v1", OPTS=[["one","1 one boll"],["apart","2 separate bolls"],["keep","3 keep as it is"]];
let A={};try{A=JSON.parse(localStorage.getItem(KEY)||"{}")}catch(e){}
function save(){try{localStorage.setItem(KEY,JSON.stringify(A))}catch(e){};document.getElementById("cnt").textContent=Object.keys(A).length+" / "+ITEMS.length+" answered"}
function set(i,v){A[i]=v;save();draw(i)}
function draw(i){const c=document.getElementById("c"+i);c.querySelectorAll("button").forEach(b=>b.className=(A[i]&&b.dataset.v==A[i])?"on":"");c.className="card"+(A[i]?" done":"")}
let cur=0;
ITEMS.forEach((x,i)=>{const d=document.createElement("div");d.id="c"+i;d.className="card";d.onclick=()=>cur=i;
d.innerHTML=`<div><b>#${i+1}</b> ${x.view}</div><img loading="lazy" src="crops/${i}.jpg"><div class="why">${x.why}</div>`+
OPTS.map(o=>`<button data-v="${o[0]}" onclick="set(${i},'${o[0]}')">${o[1]}</button>`).join("");
document.getElementById("g").appendChild(d);draw(i)});
document.addEventListener("keydown",e=>{const k="123".indexOf(e.key);if(k>=0){set(cur,OPTS[k][0]);cur=Math.min(cur+1,ITEMS.length-1);document.getElementById("c"+cur).scrollIntoView({block:"center"})}});
function dl(){const rows=[["id","view","answer"]].concat(ITEMS.map((x,i)=>[i,x.view,A[i]||"skip"]));
const b=new Blob([rows.map(r=>r.join(",")).join("\n")],{type:"text/csv"});const a=document.createElement("a");
a.href=URL.createObjectURL(b);a.download="boll_overlap_answers.csv";a.click()}
save();
</script></body></html>"""


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", nargs="?", default="build", choices=["build", "write"])
    write() if ap.parse_args().cmd == "write" else build()
