from lesion_guidance import *
import csv
from collections import Counter
from pathlib import Path
from prepare_disease_pass4 import digest
meta=json.loads((ROOT/'guidance/manifest.json').read_text())
status=list(csv.DictReader((ROOT/'accepted_03/status.csv').open()))
print(Counter((r['split'],r['state']) for r in status))
model=YOLO(str(base.V2EXT))
d=next(k for k,v in model.names.items() if v=='diseased')
for r in status:
    uid=r['uid'];f=FIELD/'crops'/f'{uid}.png'
    dest=ROOT.parent/'lesion_pilot_snapshot03/images'/r['split']/f.name
    r['in_run']=dest.exists()
    if dest.exists():assert digest(dest)==digest(f)
    r.update(patches='',coverage='',peak_patch='',peak_heatmap='',mean_heatmap='')
    if r['split']!='train':continue
    img=cv.imread(str(f));mask=img.max(2)>0
    dist=cv.distanceTransform(np.pad(mask.astype('uint8'),1),cv.DIST_L2,5)[1:-1,1:-1]
    total=np.zeros(mask.shape,np.float32);weight=np.zeros_like(total)
    patches=[(x,y,n,t) for x,y,n,t in tiles(img) if mask[y:y+n,x:x+n].mean()>=.70 and dist[y+n//2,x+n//2]>=.1*n]
    assert len(patches)==meta[uid]['count'] and digest(f)==meta[uid]['sha256']
    scores=[]
    for i in range(0,len(patches),64):
        batch=patches[i:i+64]
        for (x,y,n,t),res in zip(batch,model.predict([p[3] for p in batch],imgsz=224,device=0,verbose=False),strict=True):
            s=float(res.probs.data[d]);scores.append(s)
            total[y:y+n,x:x+n]+=s;weight[y:y+n,x:x+n]+=1
    valid=mask&(weight>0)
    r.update(patches=len(scores),coverage=meta[uid]['coverage'])
    if scores:
        heat=total[valid]/weight[valid]
        r.update(peak_patch=max(scores),peak_heatmap=float(heat.max()),mean_heatmap=float(heat.mean()))
with (ROOT/'confidence_audit.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=status[0]);w.writeheader();w.writerows(status)
for key in ('peak_patch','peak_heatmap','mean_heatmap'):
 for t in [.5,.9]:
    a=[r for r in status if r[key]!='' and r[key]>=t]
    print(key,t,len(a),Counter(r['previous_crop_grade'] for r in a),sum(r['in_run'] for r in a))
print(Counter((r['split'],r['in_run'],bool(r['patches'])) for r in status))
