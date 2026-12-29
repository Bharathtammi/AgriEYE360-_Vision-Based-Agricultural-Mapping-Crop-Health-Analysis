import csv
from collections import Counter
from PIL import Image,ImageDraw
from ultralytics import YOLO
from prepare_disease_pass4 import OUT,FIELD,base
rows=[r for r in csv.DictReader(open(OUT/'labels.csv')) if r['split'] in ('test','val')]
files=[str(FIELD/'crops'/(r['uid']+'.png')) for r in rows]
for tag,path in [('v2',base.V2),('ext',base.V2EXT),('ext2',base.RUN/'weights/best.pt')]:
    model=YOLO(str(path))
    d=list(model.names.values()).index('diseased')
    for row,res in zip(rows,model.predict(files,device=0,imgsz=224,verbose=False),strict=True):
        h,w=res.orig_shape
        row['width'],row['height']=w,h
        p=float(res.probs.data[d])
        row[tag+'_p']=round(p,5)
        row[tag]=('diseased' if p>=.6 else 'healthy') if tag=='v2' else model.names[res.probs.top1]
    print(tag,model.predictor.transforms)
    for split in ('val','test'):
        subset=[r for r in rows if r['split']==split and r['grade'].startswith('diseased')]
        print(split,Counter(r[tag] for r in subset),sum(r[tag+'_p']<.1 for r in subset),'below .1')
with open(OUT/'diagnosis.csv','w',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=rows[0])
    writer.writeheader()
    writer.writerows(rows)
cases=[r for r in rows if r['split']=='test' and (r['grade'].startswith('diseased') or r['v2']=='diseased')]
cases.sort(key=lambda r:r['grade'])
sheet=Image.new('RGB',(900,150*((len(cases)+4)//5)),'white')
draw=ImageDraw.Draw(sheet)
for i,r in enumerate(cases):
    x,y=i%5*180,i//5*150
    img=Image.open(FIELD/'crops'/(r['uid']+'.png'))
    img.thumbnail((175,110))
    sheet.paste(img,(x,y))
    draw.text((x,y+110),f"{r['uid']} {r['grade']}\n{r['width']}x{r['height']} v2 {r['v2_p']:.2f}",fill='black')
sheet.save(OUT/'cases.png')
