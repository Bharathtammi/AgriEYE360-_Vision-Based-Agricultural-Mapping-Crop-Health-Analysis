"""Exploratory spot proposals only. No labels are generated for training."""
import cv2 as cv
import numpy as np
import csv, json, shutil
from pathlib import Path
from lesion_pilot import samples, OUT, FIELD, digest
from collections import Counter

def propose(img):
    leaf=(img.max(axis=2)>0).astype('uint8')
    area=int(leaf.sum())
    if not area: raise ValueError('empty leaf')
    lab=cv.cvtColor(img,cv.COLOR_BGR2LAB).astype('float32')
    h,s,v=cv.split(cv.cvtColor(img,cv.COLOR_BGR2HSV))
    sigma=max(2,min(12,area**.5*.055))
    blur=lambda a: cv.GaussianBlur(a,(0,0),sigma)
    local=blur(lab*leaf[:,:,None])/np.maximum(blur(leaf.astype('float32'))[:,:,None],.0001)
    dark=local[:,:,0]-lab[:,:,0]
    red=lab[:,:,1]-local[:,:,1]
    light=cv.createCLAHE(clipLimit=2,tileGridSize=(4,4)).apply(lab[:,:,0].astype('uint8')).astype('float32')
    # Count local binary pattern transitions around each pixel.
    bits=np.stack([np.roll(light,(dy,dx),(0,1))>light+3 for dy,dx in
                   [(-1,0),(-1,1),(0,1),(1,1),(1,0),(1,-1),(0,-1),(-1,-1)]])
    transitions=np.sum(bits!=np.roll(bits,1,0),axis=0)
    pit=(bits.sum(axis=0)>=5)&(transitions<=2)
    enhanced=blur(light*leaf)/np.maximum(blur(leaf.astype('float32')),.0001)-light
    warm=((h<28)|(h>170)) & (s>35)
    core=cv.erode(leaf,np.ones((5,5),'uint8'),borderValue=0)>0
    seeds=core & (v>15) & (((dark>13)&(red>3)) | ((dark>7)&warm&(red>5)) | ((dark>29)&(red>0)))
    seeds |= core & pit & (enhanced>18) & (dark>6) & (red>2)
    mask=cv.morphologyEx(seeds.astype('uint8'),cv.MORPH_CLOSE,cv.getStructuringElement(cv.MORPH_CROSS,(3,3))) * core
    n,labels,stats,_=cv.connectedComponentsWithStats(mask)
    out=np.zeros_like(leaf)
    count=0
    for k,(x,y,w,t,a) in enumerate(stats[1:],1):
        if a<2 or a>area*.10 or max(w,t)>4*min(w,t) or a/(w*t)<.23: continue
        # Reject narrow components regardless of vein orientation.
        yy,xx=np.where(labels[y:y+t,x:x+w]==k)
        minor,major=np.linalg.eigvalsh(np.cov([xx,yy],bias=True)+np.eye(2)/12)
        if major>9*minor or a/(w*t)<.36: continue
        # A compact dark spot should have brighter tissue on most sides.
        yy+=y; xx+=x
        radius=max(3,int(np.sqrt(a)*1.2))
        offsets=np.arange(8)*np.pi/4
        rx=np.rint(xx.mean()+radius*np.cos(offsets)).astype(int)
        ry=np.rint(yy.mean()+radius*np.sin(offsets)).astype(int)
        valid=(rx>=0)&(ry>=0)&(rx<img.shape[1])&(ry<img.shape[0])
        rx,ry=rx[valid],ry[valid]
        ring=lab[ry,rx][leaf[ry,rx]>0]
        if len(ring)<6: continue
        center=np.median(lab[yy,xx],axis=0)
        delta=ring[:,0]-center[0]
        redness=center[1]-np.median(ring[:,1])
        if a<=9:
            if not pit[yy,xx].any() or np.mean(delta>5)<.75 or redness<3: continue
        else:
            if np.mean(delta>8)<.75 or np.mean(transitions[yy,xx]>2)>.55: continue
            if redness<5 and np.median(delta)<32: continue
        out[yy,xx]=255
        count+=1
    return out,area,count

def metrics(rows,t):
    truth=np.array([r['label']=='diseased' for r in rows])
    calls=np.array([r['percent']>=t for r in rows])
    tp=int(sum(calls&truth)); fp=int(sum(calls&~truth)); fn=int(sum(~calls&truth))
    return dict(tp=tp,fp=fp,fn=fn,tn=len(rows)-tp-fp-fn,f1=2*tp/max(1,2*tp+fp+fn))

def main():
    dest=OUT.parent/'spot_proposals_v4'
    dest.mkdir(exist_ok=False)
    for d in ('original','mask','overlay'): (dest/d).mkdir()
    shutil.copyfile(__file__,dest/'method.py.txt')
    data=samples()
    train=[(FIELD/'crops'/f'{u}.png','healthy' if r['grade']=='healthy' else 'diseased',r['grade']) for u,r in data.items() if r['split']=='train']
    val=[(f,f.parent.name,data.get(f.stem.split('_')[1],{}).get('grade','') if f.name.startswith('r3_') else '') for f in sorted((OUT/'data/val').glob('*/*.png'))]
    rows=[]; seen=set()
    for split,inputs in [('train',train),('val',val)]:
        for f,label,grade in inputs:
            key=digest(f)
            if key in seen: raise ValueError(f)
            seen.add(key)
            img=cv.imread(str(f))
            mask,area,count=propose(img)
            pixels=cv.countNonZero(mask)
            name=split+'_'+f.name
            overlay=img.copy()
            overlay[mask>0]=(255,40,240)
            shutil.copyfile(f,dest/'original'/name)
            for d,a in [('mask',mask),('overlay',overlay)]:
                if not cv.imwrite(str(dest/d/name),a): raise IOError(name)
            rows.append(dict(name=name,split=split,label=label,grade=grade,leaf_pixels=area,spot_pixels=pixels,spots=count,percent=100*pixels/area))
        if split=='train':
            def balanced(t):
                m=metrics(rows,t)
                return (m['tp']/(m['tp']+m['fn'])+m['tn']/(m['tn']+m['fp']))/2
            threshold=max([.005,.01,.025,.05,.1,.2,.3,.5,.75,1,1.5,2,3,5],key=balanced)
    for r in rows:
        r['flag']=r['percent']>=threshold
    # Frozen top-1 calls plus a second chance for moderately scored healthy crops.
    run=OUT.parent/'resolution320_20261225_170413'
    with (run/'validation_only.csv').open() as f:
        predictions={r['file']:r for r in csv.DictReader(f)}
    for r in rows:
        r.update(v2ext='',probability='',combined='')
        if r['split']=='train': continue
        name=r['name'][4:]
        pred=predictions[name]
        assert pred['truth']==r['label'] and digest(run/'data/val'/r['label']/name)==digest(dest/'original'/r['name'])
        r['v2ext']=pred['v2ext']
        r['probability']=float(pred['v2ext_p'])
        r['combined']=r['v2ext']=='diseased' or (r['v2ext']=='healthy' and r['probability']>=.20 and r['flag'])
    with (dest/'scores.csv').open('x',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
    validation=rows[len(train):]
    summary=dict(threshold_percent=threshold,train=metrics(rows[:len(train)],threshold),val=metrics(validation,threshold),leaves=metrics([r for r in validation if r['label'] in ('healthy','diseased')],threshold))
    print(summary,Counter((r['grade'] or r['label'],r['flag']) for r in validation))
    for key in ['v2ext','combined']:
        calls=[dict(r,percent=int(r[key]=='diseased' if key=='v2ext' else r[key])) for r in validation]
        summary[key]=metrics(calls,.5)
        print(key,summary[key],Counter(r['grade'] or r['label'] for r in calls if r['percent']))
    (dest/'summary.json').write_text(json.dumps(summary,indent=2))
    page="""<!doctype html><meta charset=utf-8><title>AgriEYE | Spot review</title>
<style>body{background:#11241f;color:#f4f6e9;font:16px system-ui;max-width:1100px;margin:3% auto}article{padding:18px;background:#1c352e;margin:14px 0;border-radius:12px}div{display:flex;gap:1%}img{width:100%;height:235px;object-fit:contain;background:black}a{width:32.5%}button{background:#caf2ad;padding:10px;border:0;border-radius:6px;margin:3px}small{color:#caf2ad}header{position:sticky;top:0;background:#11241f;padding:10px}</style>
<h1>Cotton leaf spot review</h1>Magenta marks proposed spots. Coverage is a pixel fraction, not verified disease severity. Click an image for native resolution.
<header>"""
    for group in ['Missed','False alarm','Hit','Correct negative','Training','All']:
        page+=f"""<button onclick="document.querySelectorAll('article').forEach(a=>a.hidden=this.innerText!='All'&&a.dataset.group!=this.innerText)">{group}</button>"""
    page+=f'<p>Original &nbsp; / &nbsp; Proposed spots &nbsp; / &nbsp; Binary mask &nbsp; &middot; &nbsp; Flag threshold {threshold}%</p></header>'
    for r in validation+rows[:len(train)]:
        group='Training' if r['split']=='train' else (('Hit' if r['flag'] else 'Missed') if r['label']=='diseased' else ('False alarm' if r['flag'] else 'Correct negative'))
        name=r['name']
        page+=f"""<article data-group="{group}"><small>{group} &middot; {name}</small><h3>{r['grade'] or r['label']} &nbsp; {r['spots']} regions &nbsp; {r['percent']:.3f}% coverage</h3><div>"""
        if r['split']=='val':
            page+=f"<p>v2ext: {r['v2ext']} | disease score {r['probability']:.3f} | combined flag: {r['combined']}</p></div><div>"
        for d in ('original','overlay','mask'):
            page+=f'<a href="{d}/{name}"><img loading="lazy" src="{d}/{name}" alt="{d}"></a>'
        page+='</div></article>'
    (dest/'index.html').write_text(page,encoding='utf8')
if __name__=='__main__': main()

