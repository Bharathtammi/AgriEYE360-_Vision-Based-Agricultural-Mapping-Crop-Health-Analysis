from pathlib import Path
import csv,cv2 as cv,numpy as np
from ultralytics import YOLO
root=Path('disease_autolabel/experiments')
data=root/'lesion_pilot_snapshot03'
run=root/'lesion_seg_pilot'
out=run/'audit'
model=YOLO(str(run/'weights/best.pt'))
files=sorted((data/'images/val').glob('*.png'))
out.mkdir(exist_ok=True)
rows=[]
page="""<meta charset=utf-8><title>AgriEYE | Lesion pilot</title><style>body{background:#112820;color:white;font:16px system-ui;margin:4%}img{width:32%;height:270px;object-fit:contain;background:black}header{position:sticky;top:0;background:#112820;padding:12px}h3{color:#daefa1}</style><header>Original / human outlines (cyan) / model masks (orange, confidence &ge; 0.25). Coverage is a fraction of visible nonblack crop pixels.</header>"""
for f,r in zip(files,model.predict(list(map(str,files)),device=0,imgsz=640,conf=.25,retina_masks=True,verbose=False,batch=4),strict=True):
    img=cv.imread(str(f));h,w=img.shape[:2];leaf=img.max(2)>0
    gt=[]
    for line in (data/'labels/val'/(f.stem+'.txt')).read_text().splitlines():
        pts=np.array(line.split()[1:],float).reshape(-1,2)*[w,h]
        mask=np.zeros((h,w),np.uint8)
        cv.fillPoly(mask,[pts.astype(np.int32)],1)
        gt.append(mask.astype(bool))
    preds=[] if r.masks is None else list(r.masks.data.cpu().numpy()>0)
    matched=set()
    for p in preds:
        pairs=[(np.sum(g&p)/max(1,np.sum(g|p)),j) for j,g in enumerate(gt) if j not in matched]
        if pairs and max(pairs)[0]>=.5:matched.add(max(pairs)[1])
    def panel(masks,color,prefix):
        union=np.logical_or.reduce([np.zeros_like(leaf)]+masks)
        show=img.copy();show[union]=color
        assert cv.imwrite(str(out/(prefix+f.name)),cv.addWeighted(img,.3,show,.7,0))
        return round(100*np.sum(union&leaf)/leaf.sum(),4)
    a=panel(gt,(255,255,0),'human');b=panel(preds,(0,130,255),'pred')
    rows.append(dict(uid=f.stem,manual=len(gt),predicted=len(preds),matched=len(matched),missed=len(gt)-len(matched),false_positives=len(preds)-len(matched),manual_pct=a,predicted_pct=b))
    page+=f'<h3>Crop {f.stem} | {len(gt)} annotated, {len(preds)} predicted, {len(matched)} matched | {a}% vs {b}%</h3>'
    for src in ['../../lesion_pilot_snapshot03/images/val/','human','pred']:
        page+=f'<a href="{src+f.name}"><img src="{src+f.name}"></a>'
(out/'index.html').write_text(page)
with (out/'coverage.csv').open('w',newline='') as stream:
    wr=csv.DictWriter(stream,fieldnames=rows[0]);wr.writeheader();wr.writerows(rows)
print({k:sum(r[k] for r in rows) for k in ['manual','predicted','matched','missed','false_positives']})
print([r for r in rows if r['manual']])
