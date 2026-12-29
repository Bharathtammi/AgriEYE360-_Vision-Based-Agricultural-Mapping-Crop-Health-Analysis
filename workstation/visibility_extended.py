from lesion_pilot import *
import cv2 as cv
import numpy as np
from PIL import Image
from ultralytics import YOLO
import train_disease_v2ext2 as prior
dest=OUT.parent/'visibility_extended'
dest.mkdir(exist_ok=False)
items={str(i['uid']):i for i in json.load(open(FIELD/'items.json'))}
meta={r['view']:r for r in csv.DictReader(open('repo/data/agrieye_output/pov_native/manifest.csv'))}
views={f.name:f for f in Path('agrieye_output/boll_detector/data_native').glob('*/images/*.jpg')}
def pad(a):
    h,w=a.shape[:2]; n=max(h,w)
    b=np.zeros((n,n,3),np.uint8);y=(n-h)//2;x=(n-w)//2;b[y:y+h,x:x+w]=a
    return b
def texture(a):
    mask=cv.erode((a.max(2)>0).astype('uint8'),np.ones((5,5),'uint8'),borderValue=0)>0
    g=cv.cvtColor(a,cv.COLOR_BGR2GRAY)
    return round(float(cv.Laplacian(g,cv.CV_32F)[mask].var()),2) if mask.any() else None
lookup={}
for crop in (FIELD/'crops').glob('*.png'):
    k=digest(crop)
    lookup[k]=crop.stem if k not in lookup else None
groups=json.load(open(OUT.parents[1]/'dataset_cls_field3/split_groups.json'))
rows=[]; images=[]; native=[]; links=[]
grades={r['uid']:r['grade'] for r in csv.DictReader((OUT/'labels.csv').open()) if r['split']=='val'}
for f in sorted((OUT/'data/val').glob('*/*.png')):
    a=cv.imread(str(f));images.append(a)
    h,w=a.shape[:2];m=a.max(2)>0
    scale=224/min(h,w); W,H=int(w*scale),int(h*scale)
    W,H=max(224,W),max(224,H)
    x,y=round((W-224)/2),round((H-224)/2)
    resized=cv.resize(m.astype('uint8'),(W,H),interpolation=cv.INTER_NEAREST)
    loss=100*(1-resized[y:y+224,x:x+224].sum()/resized.sum())
    r=dict(file=f.name,label=f.parent.name,w=w,h=h,leaf_px=int(m.sum()),center_loss_pct=round(loss,1),texture=texture(a))
    rows.append(r)
    u=lookup.get(digest(f))
    if not u:continue
    i=items[u]
    if groups.get(i['plant']+'|'+i['date'])!='val':continue
    r['grade']=grades.get(u,'') if f.name.startswith('r3_') else ''
    r['uid']=u
    key=i['plant']+'_'+i['date']+'_'+i['view']+'.jpg'
    if key not in views:continue
    x1,y1,x2,y2=i['box']
    with Image.open(views[key]) as im:
        s=im.width/1440
        old=np.array(im.resize((1440,1440),Image.Resampling.BILINEAR).crop(i['box']))[:,:,::-1]
        b=np.array(im.crop(tuple(round(z*s) for z in i['box'])))[:,:,::-1].copy()
    b[cv.resize(m.astype('uint8'),(b.shape[1],b.shape[0]),interpolation=cv.INTER_NEAREST)==0]=0
    diff=np.abs(a.astype(float)-old)[m].mean()
    r.update(source=meta.get(key,{}).get('source',''),view=key,native_w=b.shape[1],native_h=b.shape[0],mean_diff=round(diff,3),edge=min(x1,y1,1440-x2,1440-y2)==0)
    if diff>5:continue
    native.append(b);links.append(r)
    cv.imwrite(str(dest/f.name),b)
    shutil.copyfile(f,dest/('saved_'+f.name))
    cv.imwrite(str(dest/('center_'+f.name)),cv.resize(a,(W,H))[y:y+224,x:x+224])
model=YOLO(str(prior.V2EXT))
def predict(records,arr,key):
    for r,p in zip(records,model.predict(arr,imgsz=224,device=0,verbose=False),strict=True):
        r[key]=model.names[p.probs.top1]
        r[key+'_p']=round(float(p.probs.data[list(model.names.values()).index('diseased')]),4)
    print(key,len(records),Counter(r['label'] for r in records if r[key]=='diseased'))
predict(rows,images,'center')
predict(rows,list(map(pad,images)),'padded')
if native:
    predict(links,native,'native')
    predict(links,list(map(pad,native)),'native_pad')
with (dest/'quality.csv').open('x',newline='') as stream:
    writer=csv.DictWriter(stream,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
    writer.writeheader();writer.writerows(rows)
page='<meta charset=utf-8><title>AgriEYE | Detail audit</title><style>body{background:#142923;color:white;font:16px system-ui;margin:4%}img{width:31%;height:330px;object-fit:contain;background:black;margin-right:1%}h3{color:#d1ed97}</style><h1>Validation leaf detail</h1>Saved crop / approximate classifier center / higher-resolution view. Click for actual pixels. Scores are v2ext disease probabilities.'
for r in sorted(links,key=lambda r:r['grade']):
    f=r['file']
    page+=f"<h3>{f} &middot; {r['grade']} &middot; center excludes {r['center_loss_pct']}% of leaf pixels</h3><p>Saved {r['w']} x {r['h']} / native {r['native_w']} x {r['native_h']} &middot; center {r['center_p']} / padded {r['padded_p']} / native center {r['native_p']} / native padded {r['native_pad_p']}</p>"
    for prefix in ('saved_','center_',''):
        page+=f'<a href="{prefix+f}"><img loading="lazy" src="{prefix+f}"></a>'
(dest/'index.html').write_text(page,encoding='utf8')
