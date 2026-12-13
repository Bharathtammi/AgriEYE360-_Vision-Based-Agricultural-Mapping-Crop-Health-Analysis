"""
OPEN-BOLL BOX RULE review on data_native (train + valid + test).

RULE: one box around the WHOLE open boll (all its locks / all the white fibre of that boll), nothing more.

Cards where the hand boxes probably break the rule:
  split  : 2+ open hand boxes on what looks like ONE boll (locks boxed separately) -> suggest one box around them
  partial: one open hand box covers only part of the boll the model sees          -> suggest the model's bigger box
  merged : one open hand box holds 2+ separate open bolls the model sees          -> suggest the model's boxes
Each card shows NOW (green, the hand boxes) and SUGGESTED (orange). You pick: orange is right / green is right / skip.

  python build_open_rule_review.py          # predictions (cached) + review page
  python build_open_rule_review.py write    # apply answers (labels backed up first)
  --round 2 : OPEN and CLOSED bolls, fresh page boll_review/open_rule_2, answers boll_open_rule_2_answers.csv;
              cards answered "green is right" in round 1 are left out, skipped ones come back

Page   : agrieye_output/boll_review/open_rule/review.html
Answers: 'Download answers' saves boll_open_rule_answers.csv in Downloads (write reads it from there).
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
MODEL = T.HOME / "boll_det" / "weights" / "best.pt"
OUT = ROOT / "agrieye_output" / "boll_review" / "open_rule"
SPLITS = ("train", "valid", "test")
CONF = 0.3           # model open boxes used as evidence
MIN_PX = 16
ROUND = 1
CLASSES = (0,)
CSV_NAME = "boll_open_rule_answers.csv"
NAMES = {0: "open", 1: "closed"}


def predictions():
    f = OUT / "predictions.json"
    out = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
    files = [(s, p) for s in SPLITS for p in sorted((V / s / "images").glob("*.jpg")) if f"{s}/{p.name}" not in out]
    if files:
        from ultralytics import YOLO
        m = YOLO(str(MODEL))
        for i, (s, p) in enumerate(files, 1):
            out[f"{s}/{p.name}"] = [[c, round(sc, 3), [round(v, 1) for v in b]] for c, sc, b in T.detect(m, MODEL, p, 0.1)]
            if i % 10 == 0 or i == len(files):
                print(f"  {i}/{len(files)} pictures", flush=True)
                f.write_text(json.dumps(out), encoding="utf-8")
    return out


def area(b):
    return max(0, b[2] - b[0]) * max(0, b[3] - b[1])


def inside(a, b):
    """share of box a that lies inside box b"""
    iw = max(0, min(a[2], b[2]) - max(a[0], b[0])); ih = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return iw * ih / max(1e-6, area(a))


def union(bs):
    return [min(b[0] for b in bs), min(b[1] for b in bs), max(b[2] for b in bs), max(b[3] for b in bs)]


def side(b):
    return max(b[2] - b[0], b[3] - b[1])


def touch(a, b, pad=0.15):
    p = pad * max(side(a), side(b))
    return not (a[2] + p < b[0] or b[2] + p < a[0] or a[3] + p < b[1] or b[3] + p < a[1])


def cards_for(g, preds):
    """g: [(line_index, box)] open hand boxes; preds: open model boxes >= CONF. Returns cards."""
    out, used = [], set()
    # 1) model box holding 2+ hand boxes, or one hand box covering only part of it
    for sc, pb in sorted(preds, key=lambda x: -x[0]):
        hold = [(j, b) for j, b in g if j not in used and inside(b, pb) >= 0.7]
        if not hold:
            continue
        if len(hold) >= 2:
            out.append(dict(kind="split", lines=[j for j, _ in hold], old=[b for _, b in hold], new=[pb],
                            why=f"{len(hold)} hand boxes on one boll? model sees one ({100 * sc:.0f}%)"))
        elif E.iou(hold[0][1], pb) < 0.5 and area(pb) > 1.6 * area(hold[0][1]):
            out.append(dict(kind="partial", lines=[hold[0][0]], old=[hold[0][1]], new=[pb],
                            why=f"hand box covers only part of the boll? ({100 * sc:.0f}%)"))
        else:
            continue
        used |= {j for j, _ in hold}
    # 2) one hand box holding 2+ separate model boxes
    for j, b in g:
        if j in used:
            continue
        ins = [pb for sc, pb in preds if inside(pb, b) >= 0.8 and area(pb) < 0.6 * area(b)]
        keep = []
        for pb in ins:                                   # separate bolls only (not overlapping each other)
            if all(E.iou(pb, q) < 0.3 for q in keep):
                keep.append(pb)
        if len(keep) >= 2:
            out.append(dict(kind="merged", lines=[j], old=[b], new=keep,
                            why=f"one hand box around {len(keep)} bolls? model sees {len(keep)}"))
            used.add(j)
    # 3) touching hand boxes with no model support either way
    rest = [(j, b) for j, b in g if j not in used]
    groups = []
    for j, b in rest:
        hit = [G for G in groups if any(touch(b, q) for _, q in G)]
        new = [(j, b)] + [x for G in hit for x in G]
        groups = [G for G in groups if G not in hit] + [new]
    for G in groups:
        if len(G) >= 2:
            u = union([b for _, b in G])
            if side(u) <= 2.5 * max(side(b) for _, b in G):
                out.append(dict(kind="split", lines=[j for j, _ in G], old=[b for _, b in G], new=[u],
                                why=f"{len(G)} touching hand boxes - one boll?"))
    return out


def crop(im, k, boxes, colour, frame):
    cr = im.crop(frame); d = ImageDraw.Draw(cr)
    for b in boxes:
        x1, y1, x2, y2 = [v * k for v in b]
        d.rectangle((x1 - frame[0], y1 - frame[1], x2 - frame[0], y2 - frame[1]), outline=colour, width=max(3, int(2 * k)))
    cr.thumbnail((330, 330))
    return cr


def build():
    OUT.mkdir(parents=True, exist_ok=True)
    P = predictions()
    items = []
    for s in SPLITS:
        for img in sorted((V / s / "images").glob("*.jpg")):
            g = E.ground_truth(V / s / "labels" / f"{img.stem}.txt", 1440, 1440)
            for cl in CLASSES:
                op = [(j, b) for j, (c, b) in enumerate(g) if c == cl]
                if not op:
                    continue
                pr = [(sc, b) for c, sc, b in P.get(f"{s}/{img.name}", []) if c == cl and sc >= CONF and side(b) >= MIN_PX]
                for x in cards_for(op, pr):
                    x["why"] = f"{NAMES[cl].upper()}: " + x["why"]
                    items.append(dict(split=s, view=img.name, cls=cl, **x))
    if ROUND > 1:                                        # drop cards answered "green is right" in round 1
        r1 = OUT.parent / "open_rule"
        old = json.loads((r1 / "items.json").read_text(encoding="utf-8"))
        a1 = {int(r["id"]): r["answer"] for r in csv.DictReader(open(r1 / "answers.csv", encoding="utf-8"))}
        green = [(x["split"], x["view"], x["old"]) for i, x in enumerate(old) if a1.get(i) == "green"]
        def same(x, y):
            return x[0] == y[0] and x[1] == y[1] and len(x[2]) == len(y[2]) and all(
                max(E.iou(a, b) for b in y[2]) > 0.95 for a in x[2])
        n0 = len(items)
        items = [x for x in items if not any(same((x["split"], x["view"], x["old"]), g) for g in green)]
        print(f"{n0 - len(items)} cards left out (answered 'green is right' in round 1)")
        n0 = len(items)                                  # far bolls (< 40 px) and touching closed bolls without model hint out
        items = [x for x in items if side(union(x["old"] + x["new"])) >= 40 and not (x["cls"] == 1 and "touching" in x["why"])]
        print(f"{n0 - len(items)} cards left out (bolls under 40 px, or touching closed bolls the model gives no hint on)")
    (OUT / "crops").mkdir(exist_ok=True)
    for i, x in enumerate(items):
        im = Image.open(V / x["split"] / "images" / x["view"]).convert("RGB"); k = im.width / 1440
        u = [v * k for v in union(x["old"] + x["new"])]
        r = side(u) * 0.8 + 30 * k; cx, cy = (u[0] + u[2]) / 2, (u[1] + u[3]) / 2
        fr = (int(max(0, cx - r)), int(max(0, cy - r)), int(min(im.width, cx + r)), int(min(im.height, cy + r)))
        a = crop(im, k, x["old"], (0, 230, 0), fr); b = crop(im, k, x["new"], (255, 140, 0), fr)
        S = Image.new("RGB", (a.width + b.width + 8, a.height), "white"); S.paste(a, (0, 0)); S.paste(b, (a.width + 8, 0))
        S.save(OUT / "crops" / f"{i}.jpg", quality=88)
    (OUT / "items.json").write_text(json.dumps(items), encoding="utf-8")
    page = PAGE.replace("open_rule_review_v1", f"{OUT.name}_review_v1").replace("boll_open_rule_answers.csv", CSV_NAME)
    if ROUND > 1:
        page = page.replace("Open-boll box rule: ONE box around the WHOLE open boll (all its locks), nothing more",
                            "Box rule (round 2, open AND closed): ONE box around the WHOLE boll, nothing more")
    (OUT / "review.html").write_text(page.replace("__ITEMS__", json.dumps(
        [dict(view=x["view"], split=x["split"], why=x["why"]) for x in items])), encoding="utf-8")
    for s in SPLITS:
        n = [x["kind"] for x in items if x["split"] == s]
        print(f"{s:<6} {len(n)} cards  (split {n.count('split')}, partial {n.count('partial')}, merged {n.count('merged')})")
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
    for s in SPLITS:
        shutil.copytree(V / s / "labels", V / s / f"labels_before_open_rule_{stamp}")
    todo = {}
    for i, x in enumerate(items):
        if ans.get(i) == "orange":
            todo.setdefault((x["split"], x["view"]), []).append(x)
    n = dict(cards=0, removed=0, added=0)
    for (s, view), xs in todo.items():
        lf = V / s / "labels" / f"{Path(view).stem}.txt"
        lines = [l for l in lf.read_text().splitlines() if l.strip()]
        drop = {j for x in xs for j in x["lines"]}
        lines = [l for j, l in enumerate(lines) if j not in drop]
        for x in xs:
            for x1, y1, x2, y2 in x["new"]:
                lines.append(f"{x.get('cls', 0)} {(x1 + x2) / 2880:.5f} {(y1 + y2) / 2880:.5f} {(x2 - x1) / 1440:.5f} {(y2 - y1) / 1440:.5f}")
                n["added"] += 1
        n["cards"] += len(xs); n["removed"] += len(drop)
        lf.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(n, f"| backups: labels_before_open_rule_{stamp} in train/, valid/, test/")


PAGE = r"""<!doctype html><html><head><meta charset="utf-8"><title>Open-boll box rule review</title>
<style>body{font-family:Arial,sans-serif;margin:16px;background:#f4f4f4}h1{font-size:20px}
.top{position:sticky;top:0;background:#f4f4f4;padding:8px 0;z-index:2}
.grid{display:flex;flex-wrap:wrap;gap:12px}.card{background:#fff;border-radius:8px;padding:8px;width:690px;box-shadow:0 1px 3px #0003}
.card img{max-width:676px;height:auto;display:block;margin:auto}.why{font-size:13px;color:#444;margin:6px 0}
button{margin:2px;padding:6px 10px;border:1px solid #999;border-radius:5px;background:#fff;cursor:pointer}
button.on{background:#2a6fdb;color:#fff;border-color:#2a6fdb}.done{opacity:.55}</style></head><body>
<div class="top"><h1>Open-boll box rule: ONE box around the WHOLE open boll (all its locks), nothing more</h1>
<div>Left = NOW (green hand boxes). Right = SUGGESTED (orange). Pick which side follows the rule.
Keys: click a card, then 1 orange is right, 2 green is right, 3 skip. Nothing is pre-selected (unanswered = skip).
Answers are kept in this browser; press <b>Download answers</b> when done.</div>
<div><button onclick="dl()"><b>Download answers</b></button> <span id="cnt"></span></div></div>
<div class="grid" id="g"></div>
<script>
const ITEMS=__ITEMS__, KEY="open_rule_review_v1", OPTS=[["orange","orange is right"],["green","green is right"],["skip","skip / unsure"]];
let A={};try{A=JSON.parse(localStorage.getItem(KEY)||"{}")}catch(e){}
const ans=i=>A[i]||"skip";
function save(){try{localStorage.setItem(KEY,JSON.stringify(A))}catch(e){};document.getElementById("cnt").textContent=Object.keys(A).length+" / "+ITEMS.length+" answered"}
function set(i,v){A[i]=v;save();draw(i)}
function draw(i){const c=document.getElementById("c"+i);c.querySelectorAll("button").forEach(b=>b.className=(A[i]&&b.dataset.v==A[i])?"on":"");c.className="card"+(A[i]?" done":"")}
let cur=0;
ITEMS.forEach((x,i)=>{const d=document.createElement("div");d.id="c"+i;d.className="card";d.onclick=()=>cur=i;
d.innerHTML=`<div><b>#${i+1}</b> ${x.split} / ${x.view}</div><img loading="lazy" src="crops/${i}.jpg"><div class="why">${x.why}</div>`+
OPTS.map(o=>`<button data-v="${o[0]}" onclick="set(${i},'${o[0]}')">${o[1]}</button>`).join("");
document.getElementById("g").appendChild(d);draw(i)});
document.addEventListener("keydown",e=>{const k="123".indexOf(e.key);if(k>=0){set(cur,OPTS[k][0]);cur=Math.min(cur+1,ITEMS.length-1);document.getElementById("c"+cur).scrollIntoView({block:"center"})}});
function dl(){const rows=[["id","view","answer"]].concat(ITEMS.map((x,i)=>[i,x.view,ans(i)]));
const b=new Blob([rows.map(r=>r.join(",")).join("\n")],{type:"text/csv"});const a=document.createElement("a");
a.href=URL.createObjectURL(b);a.download="boll_open_rule_answers.csv";a.click()}
save();
</script></body></html>"""


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", nargs="?", default="build", choices=["build", "write"])
    ap.add_argument("--round", type=int, default=1)
    a = ap.parse_args()
    if a.round > 1:
        ROUND, CLASSES = a.round, (0, 1)
        OUT = OUT.parent / f"open_rule_{a.round}"; CSV_NAME = f"boll_open_rule_{a.round}_answers.csv"
        OUT.mkdir(parents=True, exist_ok=True)
        r1p = OUT.parent / "open_rule" / "predictions.json"      # same model: reuse its predictions
        if r1p.exists() and not (OUT / "predictions.json").exists():
            shutil.copy2(r1p, OUT / "predictions.json")
    write() if a.cmd == "write" else build()
