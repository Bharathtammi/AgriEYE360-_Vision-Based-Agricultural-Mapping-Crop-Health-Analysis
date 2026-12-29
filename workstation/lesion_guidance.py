"""Generate V6-style training guidance only. No model changes."""
from lesion_pilot import FIELD,ROOT,samples
from patch_v5 import tiles,base,YOLO,cv,np
import json

def build():
    dest=ROOT/'guidance'
    dest.mkdir(exist_ok=False)
    model=YOLO(str(base.V2EXT))
    d=next(k for k,v in model.names.items() if v=='diseased')
    meta={}
    for uid,r in samples().items():
        if r['split']!='train':continue
        img=cv.imread(str(FIELD/'crops'/f'{uid}.png'))
        mask=img.max(2)>0
        dist=cv.distanceTransform(np.pad(mask.astype('uint8'),1),cv.DIST_L2,5)[1:-1,1:-1]
        total=np.zeros(mask.shape,np.float32);weight=np.zeros_like(total)
        patches=[(x,y,n,t) for x,y,n,t in tiles(img) if mask[y:y+n,x:x+n].mean()>=.70 and dist[y+n//2,x+n//2]>=.1*n]
        for i in range(0,len(patches),64):
            batch=patches[i:i+64]
            for (x,y,n,t),res in zip(batch,model.predict([p[3] for p in batch],imgsz=224,device=0,verbose=False),strict=True):
                total[y:y+n,x:x+n]+=float(res.probs.data[d]);weight[y:y+n,x:x+n]+=1
        valid=mask&(weight>0)
        meta[uid]=dict(count=len(patches),coverage=float(valid.sum()/mask.sum()),sha256=r['sha256'])
        if valid.any():
            heat=cv.applyColorMap((255*total/np.maximum(weight,1)).astype('uint8'),cv.COLORMAP_TURBO)
            img[valid]=cv.addWeighted(img,.35,heat,.65,0)[valid]
            assert cv.imwrite(str(dest/f'{uid}.png'),img)
    (dest/'manifest.json').write_text(json.dumps(meta,indent=2))
    print(len(meta),sum(bool(m['count']) for m in meta.values()))
if __name__=='__main__':build()
