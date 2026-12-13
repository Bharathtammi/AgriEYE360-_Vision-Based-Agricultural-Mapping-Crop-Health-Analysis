"""
VIEW-QUALITY review: mark every one of the 140 different pictures as good or as having a picture problem.
No training. Quick: one picture at a time, about 5 seconds each.

  python build_view_quality.py           # build the page
  python build_view_quality.py write     # save your answers -> agrieye_output/boll_detector/data_native/view_quality.csv
  python build_view_quality.py score     # model score on GOOD views vs ALL views (test + valid = never trained on)

Problems (a picture can have several; none marked = GOOD):
  S smudge   - grey blurred patch from a dirty lens hides part of the view
  L glare    - sun glare / flare / strong backlight washes out the bolls
  F far      - mostly sky, far field, buildings: few bolls, and those tiny
  C canopy   - leaves right at the lens cover most of the view
  P person   - a person / object blocks part of the view
Output page: agrieye_output/boll_review/view_quality_native/review.html  (full-size views in agrieye_output/pov_native/views)
Answers: 'Download answers' -> Downloads/view_quality_answers.csv
"""
import csv
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
NATIVE_SPLIT = ROOT / "agrieye_output" / "boll_detector" / "data_native" / "split.csv"
OUT = ROOT / "agrieye_output" / "boll_review" / "view_quality_native"   # page uses ../../pov_native/views (full size)
CLEAN = ROOT / "agrieye_output" / "boll_detector" / "data_native"
FLAGS = {"S": "smudge", "L": "glare", "F": "far", "C": "canopy", "P": "person"}


def build():
    items = [dict(view=r["view"], split=r["split"], date=r["date"]) for r in csv.DictReader(open(NATIVE_SPLIT, encoding="utf-8"))]
    items.sort(key=lambda x: (x["date"], x["view"]))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "review.html").write_text(PAGE.replace("__ITEMS__", json.dumps(items)).replace("__FLAGS__", json.dumps(FLAGS)),
                                     encoding="utf-8")
    print(f"{len(items)} pictures. Open in your browser: {OUT / 'review.html'}")


def write():
    dls = sorted((Path.home() / "Downloads").glob("view_quality_answers*.csv"), key=lambda x: x.stat().st_mtime)
    if not dls:
        sys.exit("No answers yet: press 'Download answers' on the page.")
    print(f"Answers: {dls[-1]}")
    shutil.copy2(dls[-1], OUT / "answers.csv")
    rows = list(csv.DictReader(open(dls[-1], encoding="utf-8")))
    shutil.copy2(dls[-1], CLEAN / "view_quality.csv")
    done = [r for r in rows if r["done"] == "yes"]
    from collections import Counter
    c = Counter(f for r in done for f in r["flags"].split() if f)
    good = sum(1 for r in done if not r["flags"].strip())
    print(f"reviewed {len(done)} / {len(rows)}: good {good}, with a problem {len(done) - good}")
    for k, v in c.most_common():
        print(f"  {k:<8}{v:>4}")
    print(f"Saved: {CLEAN / 'view_quality.csv'}")


def score():
    import train_visit as T
    import rescore_boll_detector as R
    q = {Path(r["view"]).stem: r for r in csv.DictReader(open(CLEAN / "view_quality.csv", encoding="utf-8"))}
    pred = {}
    for sp in ("test", "valid"):
        f = T.HOME / "data_photo_split" / "runs" / "tile80" / f"pred_{sp}.json"
        pred.update({k: [(c, s, tuple(b)) for c, s, b in v] for k, v in json.loads(f.read_text()).items()})
    g = {}
    for sp in ("test", "valid"):
        g.update(T.gts(CLEAN / sp / "images"))
    hid = {}                                             # valid: hidden bolls (greyed) -> ignore zones, as in test
    for r in csv.DictReader(open(CLEAN / "review_log.csv", encoding="utf-8")):
        if r["answer"] == "unclear" and r["split"] == "valid":
            hid.setdefault(Path(r["view"]).stem, []).append((1, tuple(json.loads(r["box"])), True))
    for k, v in hid.items():
        if k in g:
            g[k] = g[k] + v
    groups = {"ALL views": lambda r: True, "GOOD views (no problem marked)": lambda r: not r["flags"].strip()}
    groups.update({f"  with {n}": (lambda n: lambda r: n in r["flags"].split())(n) for n in FLAGS.values()})
    L = ["Active model (tile80) on the 56 pictures it never trained on (test + valid), cleaned labels, bolls >= 24 px", "",
         f"{'views':<34}{'n':>4}{'bolls':>7}{'1 class IoU.5':>15}{'IoU.3':>8}{'2 class':>9}"]
    for name, fn in groups.items():
        ks = [k for k in g if k in q and q[k]["done"] == "yes" and fn(q[k]) and k in pred]
        if not ks:
            continue
        gg = {k: g[k] for k in ks}; pp = {k: pred[k] for k in ks}
        n = sum(1 for k in ks for x in gg[k] if len(x) == 2 and max(x[1][2] - x[1][0], x[1][3] - x[1][1]) >= 24)
        a = R.score(pp, gg, True, 24, 0.5); b = R.score(pp, gg, True, 24, 0.3); c = R.score(pp, gg, False, 24, 0.5)
        L.append(f"{name:<34}{len(ks):>4}{n:>7}{100 * a['map50']:>14.1f}%{100 * b['map50']:>7.1f}%{100 * c['map50']:>8.1f}%")
    L += ["", "Small groups (few views) are noisy. A view can be in several 'with ...' groups."]
    (OUT / "score.txt").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L) + f"\n\nSaved: {OUT / 'score.txt'}")


PAGE = r"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>View quality review</title>
<style>
body{margin:0;background:#1b1b1b;color:#eee;font:14px system-ui,sans-serif}
#bar{position:sticky;top:0;background:#262626;padding:8px 12px;z-index:2;border-bottom:1px solid #444}
button{background:#3a3a3a;color:#eee;border:1px solid #555;border-radius:4px;padding:6px 11px;margin-right:4px;cursor:pointer;font-size:14px}
button.on{background:#b3261e;border-color:#ff6b5e}
button.good{background:#1f6f3a;border-color:#4cd17f}
#img{display:block;margin:8px auto;max-height:calc(100vh - 140px);max-width:98vw}
#info{margin-top:6px;color:#ccc}
</style></head><body>
<div id="bar">
 <button onclick="go(-1)">&#9664; Back (B)</button>
 <span id="flags"></span>
 <button class="good" onclick="good()">GOOD, next (G)</button>
 <button onclick="go(1)">Done, next (N)</button>
 <button onclick="jump()">First not done</button>
 <button onclick="dl()">Download answers</button>
 <span id="prog"></span>
 <div id="info"></div>
</div>
<img id="img">
<script>
const ITEMS=__ITEMS__, FLAGS=__FLAGS__, KEY="view_quality_native_v1";
let S=JSON.parse(localStorage.getItem(KEY)||"{}"), i=+(localStorage.getItem(KEY+"_pos")||0);
function st(v){return S[v]||(S[v]={done:false,flags:[]})}
function save(){localStorage.setItem(KEY,JSON.stringify(S));localStorage.setItem(KEY+"_pos",i)}
function show(){const x=ITEMS[i], s=st(x.view);
 document.getElementById("img").src="../../pov_native/views/"+encodeURIComponent(x.view);
 document.getElementById("flags").innerHTML=Object.entries(FLAGS).map(([k,n])=>`<button class="${s.flags.includes(n)?'on':''}" onclick="tog('${n}')">${k} ${n}</button>`).join("");
 const done=ITEMS.filter(t=>st(t.view).done).length;
 document.getElementById("prog").textContent=`picture ${i+1} / ${ITEMS.length}   reviewed ${done}`;
 document.getElementById("info").innerHTML=`<b>${x.split.toUpperCase()}</b> &nbsp; ${x.view} &nbsp; `+(s.done?(s.flags.length?'<span style="color:#ff8a80">problems: '+s.flags.join(", ")+'</span>':'<span style="color:#7f7">GOOD</span>'):'not reviewed')+
  ' &nbsp; | &nbsp; S smudge (dirty lens patch) &middot; L glare/backlight &middot; F far/mostly sky &middot; C leaves at the lens cover the view &middot; P person/object';}
function tog(n){const s=st(ITEMS[i].view); s.flags=s.flags.includes(n)?s.flags.filter(f=>f!=n):s.flags.concat([n]); save(); show();}
function go(d){if(d>0){st(ITEMS[i].view).done=true;} i=Math.max(0,Math.min(ITEMS.length-1,i+d)); save(); show();}
function good(){st(ITEMS[i].view).flags=[]; go(1);}
function jump(){const k=ITEMS.findIndex(t=>!st(t.view).done); if(k>=0){i=k; save(); show();}}
document.addEventListener("keydown",e=>{const k=e.key.toUpperCase();
 if(FLAGS[k]) tog(FLAGS[k]); else if(k=="G") good(); else if(k=="N"||e.key=="ArrowRight") go(1); else if(k=="B"||e.key=="ArrowLeft") go(-1);});
function dl(){const R=[["view","split","date","done","flags"]];
 ITEMS.forEach(x=>{const s=st(x.view); R.push([x.view,x.split,x.date,s.done?"yes":"no",s.flags.join(" ")]);});
 const a=document.createElement("a"); a.href=URL.createObjectURL(new Blob([R.map(r=>r.join(",")).join("\n")],{type:"text/csv"}));
 a.download="view_quality_answers.csv"; a.click();}
show();
</script></body></html>"""


if __name__ == "__main__":
    {"write": write, "score": score}.get(sys.argv[1] if len(sys.argv) > 1 else "", build)()
