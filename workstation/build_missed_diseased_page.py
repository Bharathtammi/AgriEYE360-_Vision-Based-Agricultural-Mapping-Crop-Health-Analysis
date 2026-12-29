"""
Page of the test-A crops labelled diseased (17 Dec re-check) that v2ext2 called healthy.
The user checks: are they really diseased?
  C:\\AgriEYE\\.venv\\Scripts\\python.exe C:\\AgriEYE\\build_missed_diseased_page.py
Output: C:\\AgriEYE\\disease_autolabel\\missed_diseased\\index.html  -> download missed_answers.csv
"""
import json
import shutil
from pathlib import Path
from ultralytics import YOLO

W = Path(r"C:\AgriEYE\disease_autolabel")
SRC = W / "v2ext2_tests" / "A_old835" / "diseased"
OUT = W / "missed_diseased"
M2 = W / "models" / "disease_cls_v2ext2" / "weights" / "best.pt"
M1 = W / "models" / "disease_cls_v2ext" / "weights" / "best.pt"
V2 = W / "models" / "disease_cls" / "weights" / "best.pt"


def main():
    shutil.rmtree(OUT, ignore_errors=True); (OUT / "crops").mkdir(parents=True)
    files = sorted(SRC.glob("*.png")); imgs = [str(f) for f in files]
    m2, m1, v2 = YOLO(str(M2)), YOLO(str(M1)), YOLO(str(V2))
    r2 = m2.predict(imgs, imgsz=224, verbose=False, batch=64)
    r1 = m1.predict(imgs, imgsz=224, verbose=False, batch=64)
    r0 = v2.predict(imgs, imgsz=224, verbose=False, batch=64)
    d2 = [k for k, v in m2.names.items() if v == "diseased"][0]
    d0 = [k for k, v in v2.names.items() if v == "diseased"][0]
    items = []
    for f, a, b, c in zip(files, r2, r1, r0):
        if m2.names[int(a.probs.top1)] != "healthy":
            continue
        shutil.copy2(f, OUT / "crops" / f.name)
        items.append({"file": f.name, "p": round(float(a.probs.data[d2]), 2),
                      "v2ext": m1.names[int(b.probs.top1)], "v2": round(float(c.probs.data[d0]), 2),
                      "src": f.name.split("_image_")[0] if "_image_" in f.name else f.name.rsplit("_", 1)[0]})
    items.sort(key=lambda x: x["p"])
    (OUT / "items.json").write_text(json.dumps(items, indent=0))
    (OUT / "index.html").write_text(HTML.replace("__ITEMS__", json.dumps(items)).replace("__N__", str(len(items))),
                                    encoding="utf-8")
    print(len(items), "crops ->", OUT / "index.html")


HTML = r"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>Missed diseased (test A)</title>
<style>body{font-family:sans-serif;margin:10px;background:#f4f4f4}.g{display:flex;flex-wrap:wrap;gap:8px}
.c{background:#fff;border:3px solid #ccc;padding:4px;width:250px;font-size:12px}.c.sel{border-color:#06f}
.c img{width:250px;height:250px;object-fit:contain;image-rendering:auto;background:#222}
.a{font-weight:bold;font-size:14px}.diseased{color:#c00}.healthy{color:#080}.colour_cast{color:#909}
.other{color:#a60}.not_leaf{color:#555}.remove{color:#000}.unsure{color:#00a}
#top{position:sticky;top:0;background:#f4f4f4;padding:6px 0;z-index:2}</style></head><body>
<div id="top"><b>__N__ test-A crops you labelled diseased that v2ext2 called healthy</b> (lowest diseased score first).<br>
Click a crop, then press: <b>1</b> diseased (keep) &nbsp; <b>2</b> healthy &nbsp; <b>3</b> colour cast &nbsp;
<b>4</b> other (yellow/dry) &nbsp; <b>5</b> not a leaf &nbsp; <b>6</b> remove (glare/blurred) &nbsp; <b>0</b> unsure.
Answer moves to the next crop. Answered: <span id="n">0</span>
<button onclick="dl()">Download missed_answers.csv</button></div><div class="g" id="g"></div>
<script>const I=__ITEMS__,K={1:'diseased',2:'healthy',3:'colour_cast',4:'other',5:'not_leaf',6:'remove',0:'unsure'};
const SK='missed_v1';let A=JSON.parse(localStorage.getItem(SK)||'{}'),cur=0;
function draw(){g.innerHTML=I.map((it,i)=>`<div class="c${i==cur?' sel':''}" id="c${i}" onclick="sel(${i})"><img src="crops/${it.file}">
<div>v2ext2 diseased score ${it.p} | v2ext: ${it.v2ext} | v2: ${it.v2}<br>${it.src}</div>
<div class="a ${A[it.file]||''}">${A[it.file]||'-'}</div></div>`).join('');n.textContent=Object.keys(A).length}
function sel(i){if(i<0||i>=I.length)return;cur=i;draw();document.getElementById('c'+i).scrollIntoView({block:'nearest'})}
document.addEventListener('keydown',e=>{if(K[e.key]){A[I[cur].file]=K[e.key];localStorage.setItem(SK,JSON.stringify(A));sel(Math.min(cur+1,I.length-1));draw()}
else if(e.key=='ArrowRight')sel(cur+1);else if(e.key=='ArrowLeft')sel(cur-1)});
function dl(){const r=['file,answer'].concat(Object.entries(A).map(([f,a])=>f+','+a)).join('\n');
const l=document.createElement('a');l.href=URL.createObjectURL(new Blob([r],{type:'text/csv'}));l.download='missed_answers.csv';l.click()}
draw();</script></body></html>"""

if __name__ == "__main__":
    main()
