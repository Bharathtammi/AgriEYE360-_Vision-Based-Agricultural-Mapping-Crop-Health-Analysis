"""Spatial consensus over frozen patch predictions. No lesion truth inferred."""
from prepare_disease_pass4 import OUT
from collections import defaultdict,Counter
import csv,cv2 as cv,numpy as np
from itertools import combinations

def overlap(a,b):
    x,y,n,_=a;u,v,m,_=b
    inter=max(0,min(x+n,u+m)-max(x,u))*max(0,min(y+n,v+m)-max(y,v))
    return inter/min(n,m)**2

def run():
    src=OUT.parent/'patch_extended'
    info={r['file']:r for r in csv.DictReader(open(OUT.parent/'visibility_extended/quality.csv'))}
    patches=defaultdict(list)
    for p in csv.DictReader(open(src/'patches.csv')):
        patches[p['mode'],p['file']].append((int(p['x']),int(p['y']),int(p['size']),float(p['score'])))
    rows=list(csv.DictReader(open(src/'comparison.csv')))
    assert len(rows)==len(patches)
    dest=OUT.parent/'patch_v6'
    dest.mkdir(exist_ok=False)
    html="""<meta charset=utf-8><title>AgriEYE | Spatial review</title><style>body{background:#112924;color:#eee;font:16px system-ui;margin:4%}img{width:45%;height:290px;object-fit:contain;background:black}h3{color:#caf299}</style><h1>Spatial review</h1>Original and mean disease score from interior patches. Blue is low, red is high. Unscored pixels retain original colour. These are not lesion masks."""
    for r in sorted(rows,key=lambda r:(r['mode'],r['label'])):
        mode,f=r['mode'],r['file']
        path=OUT.parent/'visibility_extended'/f if mode=='native' else OUT/'data/val'/r['label']/f
        img=cv.imread(str(path));mask=img.max(2)>0
        dist=cv.distanceTransform(np.pad(mask.astype('uint8'),1),cv.DIST_L2,5)[1:-1,1:-1]
        total=np.zeros(mask.shape,np.float32);weight=np.zeros_like(total)
        strong=[]
        for x,y,n,s in patches[mode,f]:
            q=np.s_[y:y+n,x:x+n]
            if mask[q].mean()<.70 or dist[y+n//2,x+n//2]<.10*n:continue
            total[q]+=s;weight[q]+=1
            if s>=.5: strong.append((x,y,n,s))
        # Drop near-identical windows, require two overlapping observations.
        kept=[]
        for a in sorted(strong,key=lambda p:-p[3]):
            if all(overlap(a,b)<.85 or min(a[2],b[2])/max(a[2],b[2])<.8 for b in kept):kept.append(a)
        score=max(((a[3]+b[3])/2 for a,b in combinations(kept,2) if overlap(a,b)>=.25),default=0)
        r.update(visit=info[f]['view'][:14],interior_votes=len(kept),pair_score=round(score,5),v6=r['baseline']=='True' or score>=.60)
        assert not r['v6'] or r['rescue']=='True'
        heat=cv.applyColorMap((255*total/np.maximum(weight,1)).astype('uint8'),cv.COLORMAP_TURBO)
        valid=mask&(weight>0)
        img[valid]=cv.addWeighted(img,.35,heat,.65,0)[valid]
        name=mode+'_'+f
        assert cv.imwrite(str(dest/name),img)
        html+=f"""<h3>{name} / {r['grade'] or r['label']}</h3><p>Baseline {r['baseline']} | V5 {r['rescue']} | V6 {r['v6']} | best pair {score:.3f}</p><img loading="lazy" src="{path.as_uri()}"> <img loading="lazy" src="{name}">"""
    (dest/'index.html').write_text(html,encoding='utf8')
    with (dest/'comparison.csv').open('x',newline='') as out:
        w=csv.DictWriter(out,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    for mode in ('saved','native','matched_saved'):
        sel=[r for r in rows if r['mode']==mode or (mode=='matched_saved' and r['mode']=='saved' and ('native',r['file']) in patches)]
        print(mode,len(sel),Counter(r['label'] for r in sel))
        for k in ('baseline','rescue','v6'):
            print(k,Counter(r['grade'] or r['label'] for r in sel if str(r[k])=='True'))
if __name__=='__main__':run()
