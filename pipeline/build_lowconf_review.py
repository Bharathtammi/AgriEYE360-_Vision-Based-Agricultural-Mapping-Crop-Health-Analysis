"""
LOW-CONFIDENCE REVIEW: label the places where the model (y11) is UNSURE (10-50 %) - that is where it is confused,
usually because the labels there are unclear or inconsistent.

Cards: model boxes with confidence 0.10-0.50, >= 60 px (1440 view), train + valid + test (train first). Left out:
boxes that already match a hand label of the same class (overlap >= 0.7) and weak 2nd boxes inside a stronger one.
RED = the model's box, green = hand label OPEN, blue = hand label CLOSED, grey = hidden / ignore.

What is in the RED box?
  1 open    : the WHOLE open boll  -> hand labels on that boll are replaced by the red box (OPEN)
  2 closed  : the WHOLE closed boll -> same, CLOSED
  3 not_boll: leaf / flower / sky / nothing -> hand labels on that spot are removed (if any)
  4 unclear : hidden / blurred / can't tell -> labels there removed; valid/test: ignore zone, train: painted grey
              (train pictures have no ignore zones - hidden bolls are painted grey, as before)
  5 no_change: only part of a boll, or the hand labels are already right
  unanswered = skip

  python build_lowconf_review.py          # review page
  python build_lowconf_review.py write    # apply (labels, ignore zones and train images backed up first)

Page   : agrieye_output/boll_review/lowconf/review.html
Answers: 'Download answers' saves boll_lowconf_answers.csv in Downloads.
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
PRED = ROOT / "agrieye_output" / "boll_review" / "open_rule_2" / "predictions.json"   # y11, all splits, conf >= 0.1
OUT = ROOT / "agrieye_output" / "boll_review" / "lowconf"
LO, HI, MIN_PX = 0.10, 0.50, 60
CSV_NAME = "boll_lowconf_answers.csv"
NAMES = {0: "open", 1: "closed"}
GREY = (114, 114, 114)


def side(b):
    return max(b[2] - b[0], b[3] - b[1])


def area(b):
    return max(0, b[2] - b[0]) * max(0, b[3] - b[1])


def inside(a, b):
    """share of box a inside box b"""
    iw = max(0, min(a[2], b[2]) - max(a[0], b[0])); ih = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return iw * ih / max(1e-6, area(a))


def same_spot(label, red):
    """a hand label that is on the same boll / spot as the red box"""
    return E.iou(label, red) >= 0.4 or inside(label, red) >= 0.6


def ignores(s, stem):
    f = V / s / "ignore" / f"{stem}.txt"
    return [b for _, b in E.ground_truth(f, 1440, 1440)] if f.exists() else []


def build():
    OUT.mkdir(parents=True, exist_ok=True); (OUT / "crops").mkdir(exist_ok=True)
    P = json.loads(PRED.read_text(encoding="utf-8"))
    items = []
    for s in ("train", "valid", "test"):
        for img in sorted((V / s / "images").glob("*.jpg")):
            g = E.ground_truth(V / s / "labels" / f"{img.stem}.txt", 1440, 1440)
            ig = ignores(s, img.stem)
            boxes = T.drop_weak([(c, sc, tuple(b)) for c, sc, b in P.get(f"{s}/{img.name}", [])])
            for c, sc, b in E.nms([x for x in boxes if LO <= x[1] < HI and side(x[2]) >= MIN_PX], 0.5):
                if any(gc == c and E.iou(b, gb) >= 0.7 for gc, gb in g):
                    continue
                cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
                if any(z[0] <= cx <= z[2] and z[1] <= cy <= z[3] for z in ig):
                    continue
                on = [(gc, gb) for gc, gb in g if same_spot(gb, b)]
                hand = ("hand label here: " + ", ".join(sorted({NAMES[gc] for gc, _ in on})) + f" ({len(on)} box{'es' if len(on) > 1 else ''})"
                        if on else "no hand label here")
                items.append(dict(split=s, view=img.name, cls=c, conf=sc, box=list(b),
                                  why=f"model: {NAMES[c].upper()} {100 * sc:.0f}% - {hand}"))
    for i, x in enumerate(items):
        im = Image.open(V / x["split"] / "images" / x["view"]).convert("RGB"); k = im.width / 1440
        b = x["box"]; r = (side(b) * 1.3 + 40) * k; cx, cy = (b[0] + b[2]) / 2 * k, (b[1] + b[3]) / 2 * k
        fr = (int(max(0, cx - r)), int(max(0, cy - r)), int(min(im.width, cx + r)), int(min(im.height, cy + r)))
        cr = im.crop(fr); d = ImageDraw.Draw(cr); w = max(3, int(2 * k))
        bx = lambda z: [z[0] * k - fr[0], z[1] * k - fr[1], z[2] * k - fr[0], z[3] * k - fr[1]]
        for z in ignores(x["split"], Path(x["view"]).stem):
            d.rectangle(bx(z), outline=(150, 150, 150), width=max(2, w // 2))
        for gc, gb in E.ground_truth(V / x["split"] / "labels" / f"{Path(x['view']).stem}.txt", 1440, 1440):
            d.rectangle(bx(gb), outline=(0, 220, 0) if gc == 0 else (0, 120, 255), width=max(2, w // 2))
        d.rectangle(bx(b), outline=(255, 30, 30), width=w)
        cr.thumbnail((420, 420)); cr.save(OUT / "crops" / f"{i}.jpg", quality=88)
    (OUT / "items.json").write_text(json.dumps(items), encoding="utf-8")
    (OUT / "review.html").write_text(PAGE.replace("__ITEMS__", json.dumps(
        [dict(view=x["split"] + "/" + x["view"], why=x["why"]) for x in items])), encoding="utf-8")
    for s in ("train", "valid", "test"):
        print(f"{s:<6} {sum(x['split'] == s for x in items)} cards")
    print(f"Open in your browser: {OUT / 'review.html'}")


def yolo(c, b):
    return f"{c} {(b[0] + b[2]) / 2880:.6f} {(b[1] + b[3]) / 2880:.6f} {(b[2] - b[0]) / 1440:.6f} {(b[3] - b[1]) / 1440:.6f}"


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
    todo = {}
    for i, x in enumerate(items):
        if ans.get(i) in ("open", "closed", "not_boll", "unclear"):
            todo.setdefault((x["split"], x["view"]), []).append((x, ans[i]))
    for s in ("train", "valid", "test"):
        shutil.copytree(V / s / "labels", V / s / f"labels_before_lowconf_{stamp}")
        if (V / s / "ignore").exists():
            shutil.copytree(V / s / "ignore", V / s / f"ignore_before_lowconf_{stamp}")
    imgbk = V / "train" / f"images_before_lowconf_{stamp}"
    n = dict(set_open=0, set_closed=0, labels_removed=0, to_ignore=0, painted_grey=0)
    for (s, view), xs in todo.items():
        lf = V / s / "labels" / f"{Path(view).stem}.txt"
        lines = [l for l in lf.read_text().splitlines() if l.strip()] if lf.exists() else []
        g = E.ground_truth(lf, 1440, 1440) if lf.exists() else []
        drop, add = set(), []
        for x, a in xs:
            b = x["box"]
            on = {j for j, (gc, gb) in enumerate(g) if same_spot(gb, b)}
            drop |= on; n["labels_removed"] += len(on)
            if a in ("open", "closed"):
                add.append(yolo(0 if a == "open" else 1, b)); n["set_" + a] += 1
            elif a == "unclear":
                if s == "train":                         # train: paint the spot grey, like the other hidden bolls
                    imgbk.mkdir(exist_ok=True)
                    p = V / s / "images" / view
                    if not (imgbk / view).exists():
                        shutil.copy2(p, imgbk / view)
                    im = Image.open(p).convert("RGB"); k = im.width / 1440
                    ImageDraw.Draw(im).rectangle([v * k for v in b], fill=GREY)
                    im.save(p, quality=95); n["painted_grey"] += 1
                else:
                    igf = V / s / "ignore" / lf.name; igf.parent.mkdir(exist_ok=True)
                    ig = [l for l in igf.read_text().splitlines() if l.strip()] if igf.exists() else []
                    igf.write_text("\n".join(ig + [yolo(0, b)]) + "\n", encoding="utf-8"); n["to_ignore"] += 1
        lf.write_text("\n".join([l for j, l in enumerate(lines) if j not in drop] + add) + "\n", encoding="utf-8")
    print(n, f"| backups: labels_before_lowconf_{stamp} (+ ignore_before_lowconf_{stamp}) in each split"
             + (f", {imgbk.name} in train" if imgbk.exists() else ""))


PAGE = r"""<!doctype html><html><head><meta charset="utf-8"><title>Low-confidence review</title>
<style>body{font-family:Arial,sans-serif;margin:16px;background:#f4f4f4}h1{font-size:20px}
.top{position:sticky;top:0;background:#f4f4f4;padding:8px 0;z-index:2}
.grid{display:flex;flex-wrap:wrap;gap:12px}.card{background:#fff;border-radius:8px;padding:8px;width:440px;box-shadow:0 1px 3px #0003}
.card img{width:420px;height:auto;display:block;margin:auto}.why{font-size:13px;color:#444;margin:6px 0}
button{margin:2px;padding:6px 8px;border:1px solid #999;border-radius:5px;background:#fff;cursor:pointer}
button.on{background:#2a6fdb;color:#fff;border-color:#2a6fdb}.done{opacity:.55}</style></head><body>
<div class="top"><h1>Where the model is UNSURE: what is in the RED box?</h1>
<div><b style="color:#e22">red</b> = model box &nbsp; <b style="color:#0a0">green</b> = hand label OPEN &nbsp; <b style="color:#07f">blue</b> = hand label CLOSED &nbsp; grey = hidden/ignore<br>
<b>1 open</b> / <b>2 closed</b> = the WHOLE boll is in the red box (it becomes the label, the old labels on that boll go) &nbsp;|&nbsp;
<b>3 not a boll</b> (labels on that spot removed) &nbsp;|&nbsp; <b>4 unclear</b> (hidden: ignore zone / grey) &nbsp;|&nbsp;
<b>5 no change</b> (only part of a boll, or the hand labels are already right). Unanswered = skip.<br>
Click a card, then press 1-5. Training pictures come first.</div>
<div><button onclick="dl()"><b>Download answers</b></button> <span id="cnt"></span></div></div>
<div class="grid" id="g"></div>
<script>
const ITEMS=__ITEMS__, KEY="lowconf_review_v1",
OPTS=[["open","1 open boll"],["closed","2 closed boll"],["not_boll","3 not a boll"],["unclear","4 unclear"],["no_change","5 no change"]];
let A={};try{A=JSON.parse(localStorage.getItem(KEY)||"{}")}catch(e){}
function save(){try{localStorage.setItem(KEY,JSON.stringify(A))}catch(e){};document.getElementById("cnt").textContent=Object.keys(A).length+" / "+ITEMS.length+" answered"}
function set(i,v){A[i]=v;save();draw(i)}
function draw(i){const c=document.getElementById("c"+i);c.querySelectorAll("button").forEach(b=>b.className=(A[i]&&b.dataset.v==A[i])?"on":"");c.className="card"+(A[i]?" done":"")}
let cur=0;
ITEMS.forEach((x,i)=>{const d=document.createElement("div");d.id="c"+i;d.className="card";d.onclick=()=>cur=i;
d.innerHTML=`<div><b>#${i+1}</b> ${x.view}</div><img loading="lazy" src="crops/${i}.jpg"><div class="why">${x.why}</div>`+
OPTS.map(o=>`<button data-v="${o[0]}" onclick="set(${i},'${o[0]}')">${o[1]}</button>`).join("");
document.getElementById("g").appendChild(d);draw(i)});
document.addEventListener("keydown",e=>{const k="12345".indexOf(e.key);if(k>=0){set(cur,OPTS[k][0]);cur=Math.min(cur+1,ITEMS.length-1);document.getElementById("c"+cur).scrollIntoView({block:"center"})}});
function dl(){const rows=[["id","view","answer"]].concat(ITEMS.map((x,i)=>[i,x.view,A[i]||"skip"]));
const b=new Blob([rows.map(r=>r.join(",")).join("\n")],{type:"text/csv"});const a=document.createElement("a");
a.href=URL.createObjectURL(b);a.download="boll_lowconf_answers.csv";a.click()}
save();
</script></body></html>"""


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", nargs="?", default="build", choices=["build", "write"])
    write() if ap.parse_args().cmd == "write" else build()
