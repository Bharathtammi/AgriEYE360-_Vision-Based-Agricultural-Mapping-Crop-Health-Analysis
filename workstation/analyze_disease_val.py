from pathlib import Path
import csv
from collections import Counter
from ultralytics import YOLO
from prepare_disease_pass4 import OUT,base
root=OUT.parent/'resolution320_20261225_170413'
files=sorted((root/'data/val').glob('*/*.png'))
grades={r['uid']:r['grade'] for r in csv.DictReader((OUT/'labels.csv').open()) if r['split']=='val'}
rows=[dict(file=f.name,truth=f.parent.name,grade=grades.get(f.stem.split('_')[1],'') if f.name.startswith('r3_') else '') for f in files]
for name,path,size in [('v2',base.V2,224),('v2ext',base.V2EXT,224),('v2ext2',base.RUN/'weights/best.pt',224),('candidate',root/'candidate/weights/best.pt',320)]:
    m=YOLO(str(path))
    d=next(i for i,c in m.names.items() if c=='diseased')
    for r,res in zip(rows,m.predict(list(map(str,files)),imgsz=size,device=0,verbose=False),strict=True):
        p=float(res.probs.data[d])
        r[name+'_p']=p
        r[name]=('diseased' if p>=.6 else 'healthy') if name=='v2' else m.names[res.probs.top1]
    calls=[r for r in rows if r[name]=='diseased']
    missed=[r for r in rows if r[name]!='diseased' and r['truth']=='diseased']
    print(name,Counter(r['truth'] for r in calls),Counter(r[name] for r in missed),Counter(r['grade'] for r in calls if r['grade']))
with (root/'validation_only.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
