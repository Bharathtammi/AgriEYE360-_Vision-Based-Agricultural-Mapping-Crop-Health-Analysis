"""
Re-check page with the user's finer classes (17 Dec 2026).

New answers
  diseased | early_disease (shaded, only a few faint spots) | healthy | colour_cast (purple / brown tint) |
  dry_crumpled | yellow_nospots | not_leaf (now also stems and leaf stalks) | remove (washed-out bluish-white glare,
  dropped from the data) | unsure
Crops: every reviewed crop once (copies removed) - v2ext train + val, test A (with testA_corrections), test B, test C.
Order: v2ext least confident first (|p_diseased - 0.5|). Each crop starts with its current label; the user only
changes what is wrong. Answers download as recheck_answers.csv. No model is trained; no dataset is changed.

  C:\\AgriEYE\\.venv\\Scripts\\python.exe C:\\AgriEYE\\build_recheck_page.py
-> C:\\AgriEYE\\disease_autolabel\\recheck\\index.html
"""
import csv
import json
import re
import shutil
from pathlib import Path

from ultralytics import YOLO

W = Path(r"C:\AgriEYE\disease_autolabel")
DATA = W / "dataset_cls_v2ext"
TESTS = W / "v2ext_tests"
OUT = W / "recheck"
FL = W / "field_labels"


def start_label(cls, name):
    """Current label in the new classes."""
    if cls != "other":
        return cls
    if name.startswith("dead_"):
        return "dry_crumpled"
    if name.startswith("yellow_"):
        return "yellow_nospots"
    return "other"


def collect():
    r3 = {int(r["uid"]): r["answer"] for r in csv.DictReader(open(FL / "answers" / "answers_page1_pass2.csv"))}
    corr = {r["file"]: r["new_label"] for r in csv.DictReader(open(TESTS / "A_results" / "testA_corrections.csv"))}
    seen, items = set(), []
    sources = [(DATA / s, f"train set ({s})") for s in ("train", "val")] + \
              [(TESTS / "A_old835", "test A"), (TESTS / "B_field165", "test B"), (TESTS / "C_page1", "test C")]
    for root, where in sources:
        for c in ("diseased", "healthy", "not_leaf", "other"):
            for f in sorted((root / c).glob("*.png")):
                key = re.sub(r"^(field_\d+)_\d+\.png$", r"\1", f.name)            # field_<k>_<copy>
                key = re.sub(r"^r3_(\d+)(_\d+)?\.png$", r"r3_\1", key)            # r3_<uid>_<copy>
                if key in seen:
                    continue
                seen.add(key)
                lab = start_label(c, f.name)
                if where == "test A" and f.name in corr:
                    lab = corr[f.name]
                if key.startswith("r3_") and lab == "other":
                    lab = {"dead": "dry_crumpled", "yellow_nospots": "yellow_nospots"}.get(r3[int(key[3:])], "other")
                items.append({"key": key, "path": str(f), "where": where, "label": lab})
    return items


def main():
    items = collect()
    m = YOLO(str(W / "models" / "disease_cls_v2ext" / "weights" / "best.pt"))
    d = [k for k, v in m.names.items() if v == "diseased"][0]
    for i in range(0, len(items), 256):
        for it, r in zip(items[i:i + 256], m.predict([x["path"] for x in items[i:i + 256]], imgsz=224, verbose=False)):
            it["p"] = round(float(r.probs.data[d]), 3)
    items.sort(key=lambda x: abs(x["p"] - 0.5))
    shutil.rmtree(OUT / "crops", ignore_errors=True); (OUT / "crops").mkdir(parents=True)
    for i, it in enumerate(items):
        it["id"] = i
        shutil.copy2(it["path"], OUT / "crops" / f"{i}.png")
    (OUT / "items.json").write_text(json.dumps(items, indent=0), encoding="utf-8")
    page = [{"id": x["id"], "label": x["label"], "where": x["where"]} for x in items]
    (OUT / "index.html").write_text(HTML.replace("__ITEMS__", json.dumps(page)).replace("__N__", str(len(page))),
                                    encoding="utf-8")
    from collections import Counter
    print(len(items), "crops ->", OUT / "index.html")
    print(Counter(x["where"] for x in items)); print(Counter(x["label"] for x in items))


HTML = r"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>Re-check with finer classes</title>
<style>
body{font-family:Segoe UI,Arial,sans-serif;margin:0;background:#eee;font-size:13px}
header{position:sticky;top:0;background:#222;color:#fff;padding:8px 12px;z-index:5}
header select,header button{margin:0 6px}
.k{display:inline-block;padding:1px 6px;border-radius:3px;margin:1px 2px;color:#000}
#grid{display:flex;flex-wrap:wrap;gap:6px;padding:10px}
.t{width:180px;background:#fff;border:5px solid #bbb;border-radius:4px;padding:3px;font-size:11px;cursor:pointer}
.t img{width:172px;height:172px;object-fit:contain;background:#000;display:block}
.t.cur{outline:4px solid #2980b9}.t.ch{box-shadow:0 0 0 3px #000 inset}
</style></head><body>
<header>
<b>Re-check: __N__ crops, least confident first.</b> "auto" = sorted by Claude's colour/shape rules (__NAUTO__ crops) - please check them. Each starts with its current label. Press a key to set it (moves to the next);
<b>Enter</b> = keep and next; click to select; arrows move. Changed crops get a black frame.<br>
<span class="k" style="background:#e74c3c">1 diseased</span><span class="k" style="background:#f5b041">2 early disease (shaded, few faint spots)</span>
<span class="k" style="background:#2ecc71">3 healthy</span><span class="k" style="background:#bb8fce">4 colour cast (purple / brown)</span>
<span class="k" style="background:#a0522d;color:#fff">5 dry / crumpled</span><span class="k" style="background:#f4d03f">6 yellow, no spots</span>
<span class="k" style="background:#95a5a6">7 not a leaf (also stems, leaf stalks)</span><span class="k" style="background:#5dade2">8 remove (washed-out bluish-white glare)</span>
<span class="k" style="background:#fff">0 unsure</span>
<br>Page <select id="pg"></select> Show <select id="fs"><option value="">all</option><option value="auto">auto-sorted (check these)</option><option value="ch">changed by me</option></select>
Changed: <span id="cnt">0</span> &nbsp; <span id="tally"></span>
<button onclick="save()">Download recheck_answers.csv</button>
<label>Load <input type="file" accept=".csv" onchange="load(this.files[0])"></label>
</header>
<div id="grid"></div>
<script>
const IT=__ITEMS__, PER=300, SK='recheck_v1';
const KEYS={'1':'diseased','2':'early_disease','3':'healthy','4':'colour_cast','5':'dry_crumpled','6':'yellow_nospots','7':'not_leaf','8':'remove','0':'unsure'};
const COL={diseased:'#e74c3c',early_disease:'#f5b041',healthy:'#2ecc71',colour_cast:'#bb8fce',dry_crumpled:'#a0522d',yellow_nospots:'#f4d03f',not_leaf:'#95a5a6',remove:'#5dade2',unsure:'#fff',other:'#d4a017'};
let A=JSON.parse(localStorage.getItem(SK)||'{}'), page=+(localStorage.getItem(SK+'_page')||0), cur=0, L=[];
const lab=it=>A[it.id]||it.label, pg=document.getElementById('pg'), fs=document.getElementById('fs'), g=document.getElementById('grid');
for(let p=0;p*PER<IT.length;p++){const o=document.createElement('option');o.value=p;o.textContent=(p+1)+' ('+(p*PER+1)+'-'+Math.min(IT.length,(p+1)*PER)+')';pg.appendChild(o)}
pg.onchange=()=>{page=+pg.value;localStorage.setItem(SK+'_page',page);show()};fs.onchange=show;
function show(){pg.value=page;L=fs.value==='ch'?IT.filter(it=>it.id in A):fs.value==='auto'?IT.filter(it=>it.auto):IT.slice(page*PER,(page+1)*PER);g.innerHTML='';
  L.forEach((it,i)=>{const d=document.createElement('div');d.className='t';d.id='t'+i;
    d.innerHTML=`<img loading="lazy" src="crops/${it.id}.png"><div id="l${i}"></div>`;d.onclick=()=>sel(i);g.appendChild(d);paint(i)});
  cur=0;sel(0);stat()}
function paint(i){const it=L[i],d=document.getElementById('t'+i);d.style.borderColor=COL[lab(it)]||'#bbb';d.classList.toggle('ch',it.id in A);
  document.getElementById('l'+i).innerHTML=`#${it.id} <b>${lab(it).replace('_',' ')}</b>${it.id in A?' (was '+it.label+')':''}${it.auto&&!(it.id in A)?' <i>auto (was '+it.orig+')</i>':''}<br>${it.where}`}
function sel(i){if(i<0||i>=L.length)return;document.getElementById('t'+cur)?.classList.remove('cur');cur=i;const d=document.getElementById('t'+i);d.classList.add('cur');d.scrollIntoView({block:'nearest'})}
function stat(){document.getElementById('cnt').textContent=Object.keys(A).length;const t={};Object.values(A).forEach(v=>t[v]=(t[v]||0)+1);
  document.getElementById('tally').textContent=Object.entries(t).map(([k,v])=>k+' '+v).join(' | ')}
document.addEventListener('keydown',e=>{if(!L.length)return;const it=L[cur];
  if(KEYS[e.key]){if(KEYS[e.key]===it.label)delete A[it.id];else A[it.id]=KEYS[e.key];localStorage.setItem(SK,JSON.stringify(A));paint(cur);stat();sel(cur+1);e.preventDefault()}
  else if(e.key==='Enter'||e.key==='ArrowRight'){sel(cur+1);e.preventDefault()}else if(e.key==='ArrowLeft'){sel(cur-1);e.preventDefault()}});
function save(){let s='id,old_label,new_label\n';IT.forEach(it=>{const v=lab(it);if(v!==it.orig)s+=`${it.id},${it.orig},${v}\n`});
  const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([s],{type:'text/csv'}));a.download='recheck_answers.csv';a.click()}
function load(f){f.text().then(t=>{t.trim().split(/\r?\n/).slice(1).forEach(l=>{const p=l.split(',');if(p[2])A[+p[0]]=p[2]});localStorage.setItem(SK,JSON.stringify(A));show()})}
show();
</script></body></html>"""

if __name__ == "__main__":
    main()
