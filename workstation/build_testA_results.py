"""
Filterable results page for test A (17 Dec 2026): v2's own 835 test crops (old val), labels from review 1
(the 289 old "diseased" crops re-sorted on 15 Dec; the 546 old "healthy" crops were never reviewed).
Shows each crop with the label, v2's answer (diseased if p >= 0.5) and v2ext's answer.
Filters: label, v2 answer, v2ext answer, right/wrong; sort by v2 or v2ext diseased score.
The user can correct a label (keys 1-4 / 0); corrections download as testA_corrections.csv. No model is trained.

  C:\\AgriEYE\\.venv\\Scripts\\python.exe C:\\AgriEYE\\build_testA_results.py
-> C:\\AgriEYE\\disease_autolabel\\v2ext_tests\\A_results\\index.html
"""
import json
from pathlib import Path

from ultralytics import YOLO

W = Path(r"C:\AgriEYE\disease_autolabel")
TEST = W / "v2ext_tests" / "A_old835"
OUT = W / "v2ext_tests" / "A_results"
CLASSES = ("diseased", "healthy", "not_leaf", "other")


def main():
    files = [(c, f) for c in CLASSES for f in sorted((TEST / c).glob("*.png"))]
    imgs = [str(f) for _, f in files]
    v2 = YOLO(str(W / "models" / "disease_cls" / "weights" / "best.pt"))
    ext = YOLO(str(W / "models" / "disease_cls_v2ext" / "weights" / "best.pt"))
    d2 = [k for k, v in v2.names.items() if v == "diseased"][0]
    p2 = [float(r.probs.data[d2]) for r in v2.predict(imgs, imgsz=224, verbose=False, batch=64)]
    re = list(ext.predict(imgs, imgsz=224, verbose=False, batch=64))
    de = [k for k, v in ext.names.items() if v == "diseased"][0]
    items = []
    for i, ((c, f), p, r) in enumerate(zip(files, p2, re)):
        items.append({"id": i, "src": f"../A_old835/{c}/{f.name}", "file": f.name, "label": c,
                      "reviewed": c != "healthy" or f.name in REVIEWED,
                      "v2": "diseased" if p >= 0.5 else "healthy", "p2": round(p, 3),
                      "ext": ext.names[int(r.probs.top1)], "pe": round(float(r.probs.data[de]), 3)})
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "items.json").write_text(json.dumps(items), encoding="utf-8")
    (OUT / "index.html").write_text(HTML.replace("__ITEMS__", json.dumps(items)), encoding="utf-8")
    print(len(items), "crops ->", OUT / "index.html")


def reviewed_healthy():
    """Old-val healthy crops that review 1 moved there (the rest of the healthy ones were never reviewed)."""
    import csv
    return {r["file"] for r in csv.DictReader(open(W / "review_old_diseased" / "answers.csv"))
            if r["split"] == "val" and r["answer"] == "healthy"}


REVIEWED = reviewed_healthy()

HTML = r"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>Test A results: v2 and v2ext</title>
<style>
body{font-family:Segoe UI,Arial,sans-serif;margin:0;background:#eee;font-size:13px}
header{position:sticky;top:0;background:#222;color:#fff;padding:8px 12px;z-index:5}
header select,header button{margin:0 8px 0 3px}
#grid{display:flex;flex-wrap:wrap;gap:6px;padding:10px}
.t{width:170px;background:#fff;border:4px solid #bbb;border-radius:4px;padding:3px;font-size:11px;cursor:pointer}
.t img{width:164px;height:164px;object-fit:contain;background:#000;display:block}
.t.cur{outline:3px solid #2980b9}
.r{color:#1e8449;font-weight:bold}.w{color:#c0392b;font-weight:bold}
.k{display:inline-block;padding:0 5px;border-radius:3px;background:#555;margin:0 2px}
</style></head><body>
<header>
<b>Test A: 835 old test crops (v2's "86%" test)</b> &nbsp; Label = review 1; old "healthy" crops not reviewed are marked *.
<br>Label <select id="fl"><option value="">all</option><option>diseased</option><option>healthy</option><option>not_leaf</option><option>other</option></select>
v2 says <select id="f2"><option value="">all</option><option>diseased</option><option>healthy</option></select>
v2ext says <select id="fe"><option value="">all</option><option>diseased</option><option>healthy</option><option>not_leaf</option><option>other</option></select>
Show <select id="fw"><option value="">all</option><option value="v2w">v2 wrong</option><option value="ew">v2ext wrong</option><option value="dis">models disagree</option><option value="corr">corrected by me</option></select>
Sort <select id="so"><option value="p2">v2 diseased score</option><option value="pe">v2ext diseased score</option><option value="id">file order</option></select>
<span id="n"></span>
<br>Correct a label: click a crop, then <span class="k">1</span>diseased <span class="k">2</span>healthy <span class="k">3</span>not a leaf <span class="k">4</span>other <span class="k">0</span>undo.
Corrections: <span id="nc">0</span> <button onclick="save()">Download testA_corrections.csv</button>
<span id="sc"></span>
</header>
<div id="grid"></div>
<script>
const IT=__ITEMS__, SK='testA_corrections_v1', KEYS={'1':'diseased','2':'healthy','3':'not_leaf','4':'other'};
const COL={diseased:'#c0392b',healthy:'#2ecc71',not_leaf:'#95a5a6',other:'#d4a017'};
let C=JSON.parse(localStorage.getItem(SK)||'{}'), cur=null;
const lab=it=>C[it.id]||it.label, dz=x=>x==='diseased';
const v2ok=it=>dz(it.v2)===dz(lab(it)), eok=it=>dz(it.ext)===dz(lab(it));
['fl','f2','fe','fw','so'].forEach(i=>document.getElementById(i).onchange=show);
function show(){const fl=fl_.value,f2=f2_.value,fe=fe_.value,fw=fw_.value,so=so_.value;
  let L=IT.filter(it=>(!fl||lab(it)===fl)&&(!f2||it.v2===f2)&&(!fe||it.ext===fe)&&
    (!fw||(fw==='v2w'&&!v2ok(it))||(fw==='ew'&&!eok(it))||(fw==='dis'&&dz(it.v2)!==dz(it.ext))||(fw==='corr'&&it.id in C)));
  L.sort((a,b)=>so==='id'?a.id-b.id:b[so]-a[so]);
  const g=document.getElementById('grid');g.innerHTML='';
  L.forEach(it=>{const d=document.createElement('div');d.className='t';d.id='t'+it.id;d.style.borderColor=COL[lab(it)];
    d.innerHTML=`<img loading="lazy" src="${it.src}"><div>label <b>${lab(it)}</b>${it.reviewed?'':'*'}${it.id in C?' (corrected)':''}</div>`+
      `<div>v2: <span class="${v2ok(it)?'r':'w'}">${it.v2}</span> ${it.p2.toFixed(2)}</div><div>v2ext: <span class="${eok(it)?'r':'w'}">${it.ext}</span> ${it.pe.toFixed(2)}</div>`;
    d.onclick=()=>{document.querySelector('.cur')?.classList.remove('cur');d.classList.add('cur');cur=it.id};g.appendChild(d)});
  document.getElementById('n').textContent=L.length+' shown';document.getElementById('nc').textContent=Object.keys(C).length;score()}
const fl_=document.getElementById('fl'),f2_=document.getElementById('f2'),fe_=document.getElementById('fe'),fw_=document.getElementById('fw'),so_=document.getElementById('so');
function score(){const s=(ok,call)=>{const calls=IT.filter(it=>dz(call(it))),right=calls.filter(it=>dz(lab(it))),real=IT.filter(it=>dz(lab(it)));
    return `${Math.round(100*right.length/Math.max(1,calls.length))}% right, ${Math.round(100*right.length/Math.max(1,real.length))}% found`};
  document.getElementById('sc').textContent=' | with current labels: v2 '+s(v2ok,it=>it.v2)+' | v2ext '+s(eok,it=>it.ext)}
document.addEventListener('keydown',e=>{if(cur===null)return;const it=IT[cur];
  if(KEYS[e.key]){if(KEYS[e.key]===it.label)delete C[cur];else C[cur]=KEYS[e.key]}else if(e.key==='0')delete C[cur];else return;
  localStorage.setItem(SK,JSON.stringify(C));const keep=cur;show();const d=document.getElementById('t'+keep);if(d){d.classList.add('cur');cur=keep}});
function save(){let s='id,file,old_label,new_label\n';Object.entries(C).forEach(([i,v])=>s+=`${i},${IT[i].file},${IT[i].label},${v}\n`);
  const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([s],{type:'text/csv'}));a.download='testA_corrections.csv';a.click()}
show();
</script></body></html>"""

if __name__ == "__main__":
    main()
