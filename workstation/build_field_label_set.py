"""
Fresh blind labelling of ALL field leaves (15 Dec 2026). Labels start from scratch under the new rules.

Source: SAM 3 leaf outlines  C:\\AgriEYE\\repo\\data\\agrieye_output\\sam3_yolo_disease\\<plant>\\<date>\\<view>_polygons.json
        (1440 px frame) + view images C:\\AgriEYE\\agrieye_output\\boll_detector\\data_native\\*\\images (resized to 1440).
Outlines marked too_small are skipped. Crops are cut like the field run (pipeline.masked_crop: box, background black).
No model answer or old label is stored in the page; order is random.

  C:\\AgriEYE\\.venv\\Scripts\\python.exe C:\\AgriEYE\\build_field_label_set.py

Writes C:\\AgriEYE\\disease_autolabel\\field_labels\\ : index.html, crops\\<uid>.png, context\\<uid>.jpg, items.json
Answers (saved in the browser, downloaded as answers.csv): diseased_mild / diseased_moderate / diseased_critical /
healthy / not_leaf / yellow_nospots / dead / unsure.
"""
import csv
import glob
import json
import os
import random
import shutil
from pathlib import Path

from PIL import Image, ImageDraw

SAM = Path(r"C:\AgriEYE\repo\data\agrieye_output\sam3_yolo_disease")
POVS = [r"C:\AgriEYE\repo\data\agrieye_output\povs\*\*\*.jpg",                       # 1440 px originals (SAM 3 input)
        r"C:\AgriEYE\repo\data\agrieye_output\pov_dataset\views\**\*.jpg"]
VIEWS = r"C:\AgriEYE\agrieye_output\boll_detector\data_native\*\images\*.jpg"   # fallback (has grey boll patches)
OUT = Path(r"C:\AgriEYE\disease_autolabel\field_labels")
FRAME = 1440
CTX = 260          # context image size (px)


def masked_crop(img, poly, box):
    x1, y1, x2, y2 = box
    m = Image.new("L", (x2 - x1, y2 - y1), 0)
    ImageDraw.Draw(m).polygon([(x - x1, y - y1) for x, y in poly], fill=255)
    out = Image.new("RGB", m.size)
    out.paste(img.crop((x1, y1, x2, y2)), mask=m)
    return out


def context(img, poly, box):
    x1, y1, x2, y2 = box
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    half = max(x2 - x1, y2 - y1, 60) * 1.6
    l, t = int(max(0, cx - half)), int(max(0, cy - half))
    r, b = int(min(FRAME, cx + half)), int(min(FRAME, cy + half))
    c = img.crop((l, t, r, b)).copy()
    ImageDraw.Draw(c).polygon([(x - l, y - t) for x, y in poly], outline=(255, 0, 255), width=max(2, int(2 * half / CTX)))
    c.thumbnail((CTX, CTX))
    return c


def main():
    views = {}
    for f in glob.glob(VIEWS):
        views[os.path.basename(f)[:-4].split("_", 2)[2]] = f       # P01_2026-07-31_<view>.jpg -> <view>
    for pat in reversed(POVS):                                      # originals win over the fallback
        for f in glob.glob(pat, recursive=True):
            views[os.path.basename(f)[:-4]] = f
    shutil.rmtree(OUT, ignore_errors=True)
    (OUT / "crops").mkdir(parents=True); (OUT / "context").mkdir()
    items, missing = [], []
    for oc in sorted(SAM.glob("*/*/*_objects.csv")):
        plant, date, view = oc.parent.parent.name, oc.parent.name, oc.name.replace("_objects.csv", "")
        if view not in views:
            missing.append(view); continue
        polys = {p["id"]: p["polygon"] for p in json.load(open(str(oc).replace("_objects.csv", "_polygons.json")))}
        img = Image.open(views[view]).convert("RGB").resize((FRAME, FRAME), Image.BILINEAR)
        for r in csv.DictReader(open(oc)):
            if r["label"] == "too_small":
                continue
            box = [int(float(r[k])) for k in ("x1", "y1", "x2", "y2")]
            if box[2] - box[0] < 4 or box[3] - box[1] < 4:
                continue
            items.append({"plant": plant, "date": date, "view": view, "obj": int(r["id"]), "box": box,
                          "_crop": masked_crop(img, polys[int(r["id"])], box),
                          "_ctx": context(img, polys[int(r["id"])], box)})
    random.Random(15).shuffle(items)
    for uid, it in enumerate(items):
        it["uid"] = uid
        it.pop("_crop").save(OUT / "crops" / f"{uid}.png")
        it.pop("_ctx").save(OUT / "context" / f"{uid}.jpg", quality=88)
    (OUT / "items.json").write_text(json.dumps(items, indent=0), encoding="utf-8")
    page = [{"uid": it["uid"]} for it in items]                  # page shows no plant/date/model info
    (OUT / "index.html").write_text(HTML.replace("__ITEMS__", json.dumps(page)).replace("__N__", str(len(page))).replace("__EXAMPLES__", ""),
                                    encoding="utf-8")
    print(len(items), "leaves from", len({(i['view']) for i in items}), "views ->", OUT / "index.html")
    if missing:
        print("views with no image (skipped):", missing)


HTML = r"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>Field leaf labels</title>
<style>
body{font-family:Segoe UI,Arial,sans-serif;margin:0;background:#eee}
header{position:sticky;top:0;background:#222;color:#fff;padding:8px 12px;z-index:5;font-size:13px}
header button,header select{margin-left:6px}
.k{display:inline-block;padding:1px 6px;border-radius:3px;margin:1px 2px;color:#000}
#grid{display:flex;flex-wrap:wrap;gap:8px;padding:10px}
.t{background:#fff;border:5px solid #bbb;border-radius:5px;padding:4px;font-size:12px;cursor:pointer}
.t .ims{display:flex;gap:4px}
.t img.c{width:220px;height:220px;object-fit:contain;background:#000}
.t img.x{width:220px;height:220px;object-fit:contain;background:#444}
.t.cur{outline:4px solid #2980b9}
.lab{font-weight:bold;margin-top:2px}
</style></head><body>
<header>
<b>Field leaves: __N__</b> &nbsp; Left: the leaf. Right: where it sits (pink outline). Press a key: the label is saved and the next leaf is selected. Click a leaf to select it. Arrow keys move.<br>
Diseased: <span class="k" style="background:#f5b7b1">1 mild (&lt;10% spots)</span><span class="k" style="background:#e74c3c">2 moderate (10-30%, merging)</span><span class="k" style="background:#922b21;color:#fff">3 critical (&gt;30%, dead patches, tearing)</span>
&nbsp;<span class="k" style="background:#2ecc71">4 healthy (also reddish / shaded)</span><span class="k" style="background:#95a5a6">5 not a leaf</span>
<span class="k" style="background:#d4a017">6 other (yellow no spots, dry / dead)</span><span class="k" style="background:#fff">0 unsure</span>
<br><b>Leaf rule:</b> a leaf if at least about half of one cotton leaf is visible and the outline holds only that leaf.
Not a leaf: weeds / grass, bracts or parts around bolls and flowers, stems, leaves washed out white against the sky, thin edge slivers, outlines over 2+ leaves.
<details style="display:inline"><summary style="display:inline;cursor:pointer;color:#7fb3d5">examples</summary>__EXAMPLES__</details>
<br>Page <select id="pg"></select> &nbsp; Done: <span id="cnt">0</span>/__N__ &nbsp; <span id="tally"></span>
<button onclick="save()">Download answers.csv</button>
<label style="margin-left:8px">Load answers.csv <input type="file" accept=".csv" onchange="load(this.files[0])"></label>
</header>
<div id="grid"></div>
<script>
const ITEMS=__ITEMS__, PER=300, SK='field_labels_v1';
const KEYS={'1':'diseased_mild','2':'diseased_moderate','3':'diseased_critical','4':'healthy','5':'not_leaf','6':'other','0':'unsure'};
const MERGE={yellow_nospots:'other',dead:'other'};   // 16 Dec 2026: yellow + dry/dead merged into "other"
const COL={diseased_mild:'#f5b7b1',diseased_moderate:'#e74c3c',diseased_critical:'#922b21',healthy:'#2ecc71',not_leaf:'#95a5a6',other:'#d4a017',unsure:'#fff'};
let A=JSON.parse(localStorage.getItem(SK)||'{}');for(const k in A)if(MERGE[A[k]])A[k]=MERGE[A[k]];localStorage.setItem(SK,JSON.stringify(A));
let page=+(localStorage.getItem(SK+'_page')||0), cur=0;
const pg=document.getElementById('pg'), g=document.getElementById('grid');
for(let p=0;p*PER<ITEMS.length;p++){const o=document.createElement('option');o.value=p;o.textContent=(p+1)+' ('+(p*PER+1)+'-'+Math.min(ITEMS.length,(p+1)*PER)+')';pg.appendChild(o)}
pg.onchange=()=>{page=+pg.value;localStorage.setItem(SK+'_page',page);show()};
function show(){pg.value=page;g.innerHTML='';const its=ITEMS.slice(page*PER,(page+1)*PER);
  its.forEach((it,i)=>{const d=document.createElement('div');d.className='t';d.id='t'+i;
    d.innerHTML=`<div class="ims"><img class="c" loading="lazy" src="crops/${it.uid}.png"><img class="x" loading="lazy" src="context/${it.uid}.jpg"></div><div class="lab" id="l${i}"></div>`;
    d.onclick=()=>sel(i);g.appendChild(d);paint(i)});
  cur=its.findIndex(it=>!(it.uid in A));if(cur<0)cur=0;sel(cur);stat()}
function its(){return ITEMS.slice(page*PER,(page+1)*PER)}
function paint(i){const u=its()[i].uid,a=A[u];document.getElementById('t'+i).style.borderColor=a?COL[a]:'#bbb';
  document.getElementById('l'+i).textContent='#'+u+' '+(a?a.replace('_',' '):'')}
function sel(i){const n=its().length;if(i<0||i>=n)return;document.getElementById('t'+cur)?.classList.remove('cur');cur=i;
  const d=document.getElementById('t'+i);d.classList.add('cur');d.scrollIntoView({block:'nearest'})}
function stat(){document.getElementById('cnt').textContent=Object.keys(A).length;const t={};Object.values(A).forEach(v=>t[v]=(t[v]||0)+1);
  document.getElementById('tally').textContent=Object.entries(t).map(([k,v])=>k+' '+v).join(' | ')}
document.addEventListener('keydown',e=>{
  if(KEYS[e.key]){A[its()[cur].uid]=KEYS[e.key];localStorage.setItem(SK,JSON.stringify(A));paint(cur);stat();sel(cur+1);e.preventDefault()}
  else if(e.key==='ArrowRight'){sel(cur+1);e.preventDefault()} else if(e.key==='ArrowLeft'){sel(cur-1);e.preventDefault()}});
function save(){let s='uid,answer\n';ITEMS.forEach(it=>{if(it.uid in A)s+=it.uid+','+A[it.uid]+'\n'});
  const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([s],{type:'text/csv'}));a.download='answers.csv';a.click()}
function load(f){f.text().then(t=>{t.trim().split(/\r?\n/).slice(1).forEach(l=>{const p=l.split(',');if(p[1])A[+p[0]]=MERGE[p[1]]||p[1]});
  localStorage.setItem(SK,JSON.stringify(A));show()})}
show();
</script></body></html>"""

if __name__ == "__main__":
    main()
