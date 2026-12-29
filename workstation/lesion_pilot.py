"""Build a local lesion review page or convert its reviewed polygons to YOLO segmentation."""
import json, csv, sys, shutil, math
from pathlib import Path
from collections import Counter
from prepare_disease_pass4 import OUT, FIELD, digest

ROOT = OUT.parent / 'lesion_pilot'
def samples():
    records = {}
    for r in csv.DictReader((OUT/'labels.csv').open()):
        uid,s,g = r['uid'],r['split'],r['grade']
        if s not in ('train','val') or not (g.startswith('diseased_') or g=='healthy'):
            continue
        c = 'healthy' if g=='healthy' else 'diseased'
        f = OUT/'data'/s/c/f'r3_{uid}_0.png'
        if f.exists():
            if digest(f)!=r['sha256'] or digest(FIELD/'crops'/f'{uid}.png')!=r['sha256']:
                raise ValueError(uid)
            records[uid]=r
    if len({r['sha256'] for r in records.values()})!=len(records):
        raise ValueError('Duplicate crops')
    return records

def encode(polys):
    if not isinstance(polys,list):
        raise ValueError('Expected polygon list')
    lines=[]
    for p in polys:
        if len(p)<3 or any(len(pt)!=2 or any(type(v) not in (float,int) or not 0<=v<=1 for v in pt) for pt in p):
            raise ValueError('Invalid normalized coordinates')
        if len(set(map(tuple,p)))!=len(p) or abs(sum(x*b-y*a for (x,y),(a,b) in zip(p,p[1:]+p[:1])))<1e-10:
            raise ValueError('Degenerate polygon')
        lines.append('0 '+' '.join(f'{v:.9f}' for pt in p for v in pt))
    return '\n'.join(lines)

def convert(source, dest):
    records=samples()
    labels=json.loads(source.read_text(encoding='utf-8-sig'))
    plan=[]
    for uid,item in labels.items():
        r=records[uid]
        if item['hash']!=r['sha256']:
            raise ValueError(uid)
        if item['state']=='skip':
            continue
        data=encode(item['polys'])
        if item['state']!=('positive' if data else 'negative'):
            raise ValueError(uid)
        plan.append((uid,r['split'],data))
    if not plan:
        raise ValueError('No completed reviews')
    dest.mkdir(parents=True,exist_ok=False)
    for uid,s,data in plan:
        for folder in ('images','labels'):
            (dest/folder/s).mkdir(parents=True,exist_ok=True)
        shutil.copyfile(FIELD/'crops'/f'{uid}.png',dest/'images'/s/f'{uid}.png')
        (dest/'labels'/s/f'{uid}.txt').write_text(data)
    shutil.copyfile(source,dest/'reviews.json')
    if all(any(part==s and data for _,part,data in plan) for s in ('train','val')):
        (dest/'data.yaml').write_text(f'path: {dest.resolve().as_posix()}\ntrain: images/train\nval: images/val\nnames: [lesion]\n')
    print(Counter((s,bool(data)) for _,s,data in plan))

if __name__=='__main__':
    if len(sys.argv)==3:
        convert(Path(sys.argv[1]),Path(sys.argv[2]))
    else:
        ROOT.mkdir(exist_ok=True)
        meta=json.loads((ROOT/'guidance/manifest.json').read_text())
        rows=[]
        for uid,r in samples().items():
            m=meta.get(uid) if r['split']=='train' else None
            if m and m['sha256']!=r['sha256']:
                raise ValueError(uid)
            rows.append(dict(uid=uid,split=r['split'],sha256=r['sha256'],
                             coverage=m['coverage'] if m and m['count'] else 0))
        from pilot_drafts import choose,suggest
        records=samples()
        pilot=choose(records)
        for r in rows:
            r['drafts']=suggest(r['uid']) if r['uid'] in pilot else []
        rows.sort(key=lambda r:pilot.index(r['uid']) if r['uid'] in pilot else 25+(r['split']=='val'))
        with (ROOT/'pilot_manifest.csv').open('w',newline='') as stream:
            w=csv.writer(stream)
            w.writerow(['uid','visit','crop_grade','draft_count'])
            for r in rows[:25]:
                u=r['uid']
                w.writerow([u,records[u]['visit'],records[u]['grade'],len(r['drafts'])])
        print(Counter(r['split'] for r in rows))
        html=Path(__file__).with_suffix('.html').read_text(encoding='utf8')
        (ROOT/'index.html').write_text(html.replace('/*ROWS*/',json.dumps(rows)),encoding='utf8')
