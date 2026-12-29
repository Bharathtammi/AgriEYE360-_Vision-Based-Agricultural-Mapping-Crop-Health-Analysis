"""Frozen v2ext, validation only. Patch scores indicate classification, not lesion masks."""
from prepare_disease_pass4 import OUT, base
import csv,json,cv2 as cv,numpy as np
from ultralytics import YOLO
from pathlib import Path
from math import ceil
from collections import Counter

src=OUT.parent/'visibility_extended'
def tiles(a):
    h,w=a.shape[:2]
    for n in sorted({min(s,min(h,w)) for s in (112,224)}|{max(1,min(h,w)//2)}):
        if n<32: continue
        def grid(length):
            return np.linspace(0,length-n,1+ceil((length-n)/(n*.5))).round().astype(int)
        for y in grid(h):
            for x in grid(w):
                t=a[y:y+n,x:x+n]
                if np.mean(t.max(2)>0)>=.40:
                    yield int(x),int(y),n,t

def write(path,rows):
    with path.open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)

def run():
    dest=OUT.parent/'patch_extended'
    dest.mkdir(exist_ok=False)
    model=YOLO(str(base.V2EXT))
    d=next(k for k,v in model.names.items() if v=='diseased')
    rows=[];patches=[];images=[]
    for r in csv.DictReader((src/'quality.csv').open()):
        for mode in ['saved','native']:
            if mode=='native' and not r['native']:continue
            f=src/r['file'] if mode=='native' else OUT/'data/val'/r['label']/r['file']
            a=cv.imread(str(f));assert a is not None
            row=dict(mode=mode,file=f.name,label=r['label'],grade=r['grade'],source=r['source'],baseline=r['center' if mode=='saved' else 'native']=='diseased')
            rows.append(row)
            for x,y,n,t in tiles(a):
                patches.append(dict(mode=mode,file=f.name,x=x,y=y,size=n))
                images.append(t.copy())
    print(len(images),'patches',flush=True)
    for i in range(0,len(images),64):
        results=model.predict(images[i:i+64],device=0,imgsz=224,verbose=False,batch=64)
        for p,res in zip(patches[i:i+64],results,strict=True):
            p.update(score=float(res.probs.data[d]),prediction=model.names[res.probs.top1])
    write(dest/'patches.csv',patches)
    page='<meta charset=utf-8><title>AgriEYE | Patch results</title><style>body{background:#102720;color:#f3f7df;font:16px system-ui;margin:4%}img{width:30%;height:240px;object-fit:contain;background:black}article{border-bottom:1px solid #566;padding:12px}h3{color:#b7ec98}</style><h1>Patch review / v2ext</h1>Full input, highest disease score patch. A high score does not establish lesion location. Votes count patches predicting disease. Rescue requires two votes at 0.50 or higher plus a mean of at least 0.60 for the two best votes.'
    for r in rows:
        group=[(p,t) for p,t in zip(patches,images) if (p['mode'],p['file'])==(r['mode'],r['file'])]
        group.sort(key=lambda z:-z[0]['score'])
        votes=[p['score'] for p,t in group if p['prediction']=='diseased']
        strong=[s for s in votes if s>=.5]
        r.update(count=len(group),votes=len(votes),maximum=group[0][0]['score'] if group else 0,any_vote=bool(votes),rescue=r['baseline'] or (len(strong)>=2 and sum(strong[:2])>=1.2))
        if not group:continue
        name=r['mode']+'_'+r['file']
        f=src/r['file'] if r['mode']=='native' else OUT/'data/val'/r['label']/r['file']
        assert cv.imwrite(str(dest/name),group[0][1])
        page+=f"""<article><h3>{name} &middot; {r['grade'] or r['label']}</h3>Baseline {r['baseline']} | Votes {len(votes)}/{len(group)} | Peak {r['maximum']:.3f} | Combined {r['rescue']}<br><a href="{f.as_uri()}"><img loading="lazy" src="{f.as_uri()}"></a> <img loading="lazy" src="{name}"></article>"""
    write(dest/'comparison.csv',rows)
    (dest/'index.html').write_text(page,encoding='utf8')
    summary={}
    for mode in ['saved','native','matched_saved']:
        selected=[r for r in rows if r['mode']==mode or (mode=='matched_saved' and r['mode']=='saved' and any(b['mode']=='native' and b['file']==r['file'] for b in rows))]
        print(mode,len(selected),'no tiles',sum(not r['count'] for r in selected))
        summary[mode]={}
        for k in ['baseline','any_vote','rescue']:
            c=Counter(('t' if r[k]==(r['label']=='diseased') else 'f')+('p' if r[k] else 'n') for r in selected)
            c['mild']=sum(r[k] and r['grade']=='diseased_mild' for r in selected)
            print(k,dict(c));summary[mode][k]=dict(c)
    (dest/'summary.json').write_text(json.dumps(summary,indent=2))
if __name__=='__main__':run()
