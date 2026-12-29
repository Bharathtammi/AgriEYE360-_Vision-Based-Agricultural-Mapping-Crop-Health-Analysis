"""
Review page for the OLD "diseased" leaf crops (15 Dec 2026).

The old hand-sorted "diseased" crops (from disease_autolabel/dataset_cls, copied into
dataset_cls_field3/{train,val}/diseased - every file NOT starting with field_) include shaded,
reddish, dry and fragment crops. This page lets the user re-sort each one. No model is used.

  C:\\AgriEYE\\.venv\\Scripts\\python.exe C:\\AgriEYE\\build_old_diseased_review.py

Writes C:\\AgriEYE\\disease_autolabel\\review_old_diseased\\ (index.html, crops\\, items.json).
Crops are shown least-spotty first (pixel spot measure, no AI), so the likely wrong ones come first.
Answers: diseased / healthy (incl. reddish or shaded) / not_leaf / yellow_nospots (-> other) /
dead (dry or senescent). The page saves them in the browser and downloads answers.csv.
Nothing in the datasets is changed by this script.
"""
import json
import shutil
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

W = Path(r"C:\AgriEYE\disease_autolabel")
SRC = W / "dataset_cls_field3"
OUT = W / "review_old_diseased"


def spot_score(path):
    """Pale specks + dark lesions vs the local leaf colour (same measure as review_leaf_sorting.py)."""
    im = Image.open(path).convert("RGB")
    if min(im.size) < 40:
        return -1.0
    im.thumbnail((256, 256))
    leaf = np.asarray(im).max(axis=2) > 12
    inner = np.asarray(Image.fromarray(leaf.astype(np.uint8) * 255).filter(ImageFilter.MinFilter(9))) > 0
    n = int(inner.sum())
    if n < 600:
        return -1.0
    g = im.convert("L")
    lum = np.asarray(g).astype(int)
    med = np.asarray(g.filter(ImageFilter.MedianFilter(11))).astype(int)
    s = np.asarray(im.convert("HSV"))[..., 1].astype(int)
    pale = inner & (lum - med > 30) & (s < 110)
    dark = inner & (med - lum > 35)
    return float(4.0 * pale.sum() / n + 3.0 * dark.sum() / n)


HTML = r"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>Old diseased crops review</title>
<style>
body{font-family:Segoe UI,Arial,sans-serif;margin:0;background:#f3f3f3}
header{position:sticky;top:0;background:#222;color:#fff;padding:8px 12px;z-index:5}
header button{margin-left:6px;padding:4px 10px}
.k{display:inline-block;padding:1px 6px;border-radius:3px;margin:0 2px;color:#000}
#grid{display:flex;flex-wrap:wrap;gap:6px;padding:10px}
.t{width:178px;background:#fff;border:4px solid #c0392b;border-radius:4px;padding:3px;font-size:11px}
.t img{width:170px;height:170px;object-fit:contain;background:#000;display:block}
.t .b{display:flex;gap:2px;margin-top:3px}.t .b button{flex:1;padding:2px 0;font-size:11px;border:1px solid #999;cursor:pointer}
.t.hov{outline:3px solid #2980b9}
</style></head><body>
<header>
 <b>Old "diseased" crops: __N__</b> &nbsp; least spotty first. Hover a crop and press a key, or click a button.
 <span class="k" style="background:#e74c3c">1 diseased</span><span class="k" style="background:#2ecc71">2 healthy (also reddish / shaded)</span>
 <span class="k" style="background:#95a5a6">3 not a leaf</span><span class="k" style="background:#f1c40f">4 yellow, no spots</span>
 <span class="k" style="background:#a0522d;color:#fff">5 dry / dead</span>
 <br>Changed: <span id="cnt">0</span> &nbsp; <span id="tally"></span>
 <button onclick="save()">Download answers.csv</button>
 <label style="margin-left:8px">Load answers.csv <input type="file" accept=".csv" onchange="load(this.files[0])"></label>
</header>
<div id="grid"></div>
<script>
const ITEMS=__ITEMS__;
const C={diseased:'#c0392b',healthy:'#2ecc71',not_leaf:'#95a5a6',yellow_nospots:'#f1c40f',dead:'#a0522d'};
const KEYS={'1':'diseased','2':'healthy','3':'not_leaf','4':'yellow_nospots','5':'dead'};
const LAB={diseased:'D',healthy:'H',not_leaf:'N',yellow_nospots:'Y',dead:'X'};
const SK='old_diseased_review_v1';
let A=JSON.parse(localStorage.getItem(SK)||'{}'), hov=null;
const g=document.getElementById('grid');
ITEMS.forEach(it=>{
  const d=document.createElement('div');d.className='t';d.id='t'+it.id;
  d.innerHTML=`<img loading="lazy" src="crops/${it.id}.png"><div>#${it.id} ${it.split} &middot; spots ${it.spot}</div><div class="b">`+
   Object.keys(C).map(c=>`<button style="background:${C[c]}" onclick="set(${it.id},'${c}')">${LAB[c]}</button>`).join('')+'</div>';
  d.onmouseenter=()=>{hov=it.id;d.classList.add('hov')};d.onmouseleave=()=>{hov=null;d.classList.remove('hov')};
  g.appendChild(d);
});
function paint(id){document.getElementById('t'+id).style.borderColor=C[A[id]||'diseased']}
function set(id,c){if(c==='diseased')delete A[id];else A[id]=c;localStorage.setItem(SK,JSON.stringify(A));paint(id);stat()}
function stat(){const n=Object.keys(A).length;document.getElementById('cnt').textContent=n;
  const t={};ITEMS.forEach(it=>{const c=A[it.id]||'diseased';t[c]=(t[c]||0)+1});
  document.getElementById('tally').textContent=Object.entries(t).map(([k,v])=>k+' '+v).join(' | ')}
document.addEventListener('keydown',e=>{if(hov!==null&&KEYS[e.key])set(hov,KEYS[e.key])});
function save(){let s='id,file,split,answer\n';ITEMS.forEach(it=>s+=`${it.id},${it.file},${it.split},${A[it.id]||'diseased'}\n`);
  const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([s],{type:'text/csv'}));a.download='answers.csv';a.click()}
function load(f){f.text().then(t=>{A={};t.trim().split(/\r?\n/).slice(1).forEach(l=>{const p=l.split(',');if(p[3]&&p[3]!=='diseased')A[+p[0]]=p[3]});
  localStorage.setItem(SK,JSON.stringify(A));ITEMS.forEach(it=>paint(it.id));stat()})}
ITEMS.forEach(it=>paint(it.id));stat();
</script></body></html>"""


def main():
    files = []
    for split in ("train", "val"):
        files += [(split, f) for f in sorted((SRC / split / "diseased").glob("*.png")) if not f.name.startswith("field_")]
    scored = sorted(((spot_score(f), split, f) for split, f in files), key=lambda x: x[0])
    shutil.rmtree(OUT / "crops", ignore_errors=True)
    (OUT / "crops").mkdir(parents=True)
    items = []
    for i, (s, split, f) in enumerate(scored):
        shutil.copy2(f, OUT / "crops" / f"{i}.png")
        items.append({"id": i, "file": f.name, "split": split, "spot": round(s, 3)})
    (OUT / "items.json").write_text(json.dumps(items, indent=1), encoding="utf-8")
    (OUT / "index.html").write_text(HTML.replace("__N__", str(len(items))).replace("__ITEMS__", json.dumps(items)),
                                    encoding="utf-8")
    print(len(items), "crops ->", OUT / "index.html")


if __name__ == "__main__":
    main()
