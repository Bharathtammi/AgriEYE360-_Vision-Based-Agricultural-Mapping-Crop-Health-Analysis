"""Prepare an isolated pass-4 dataset. No model training or source edits."""
import csv
import json
import shutil
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
import train_disease_v2ext2 as base

FIELD = base.W / 'field_labels'
OUT = base.W / 'experiments' / 'pass4_review_v1'

def digest(f):
    return sha256(f.read_bytes()).hexdigest()

def prepare():
    groups = json.loads((base.W / 'dataset_cls_field3/split_groups.json').read_text())
    items = {i['uid']: i for i in json.loads((FIELD / 'items.json').read_text())}
    with (FIELD / 'answers/answers_page1_pass4.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 300 or len({int(r['uid']) for r in rows}) != 300:
        raise ValueError('Unexpected page 1 IDs')
    old = defaultdict(set)
    held = set()
    for f in base.TESTS.glob('*/*/*.png'):
        held.add(digest(f))
    candidates = defaultdict(list)
    for f in base.DATA.glob('*/*/*.png'):
        split, label = f.parts[-3:-1]
        h = digest(f)
        if f.name.startswith('r3_'):
            uid = int(f.name.split('_')[1])
            if digest(FIELD / 'crops' / f'{uid}.png') != h:
                raise ValueError(f)
            old[uid].add((split,label))
        else:
            candidates[h].append((split,label,f,f.name))
    changes = []
    for r in rows:
        uid, grade = int(r['uid']), r['answer']
        i = items[uid]
        visit = i['plant'] + '|' + i['date']
        split = groups[visit]
        f = FIELD / 'crops' / f'{uid}.png'
        h = digest(f)
        label = 'diseased' if grade.startswith('diseased_') else grade
        if label not in (*base.CLASSES,'unsure'):
            raise ValueError(grade)
        if old[uid] and {s for s,c in old[uid]} != {split}:
            raise ValueError(uid)
        changes.append((uid,visit,split,','.join(sorted(c for s,c in old[uid])),grade,h))
        if split == 'test' or grade == 'unsure':
            held.add(h)
        else:
            for k in range(3 if split == 'train' else 1):
                candidates[h].append((split,label,f,f'r3_{uid}_{k}.png'))
    plan = []
    excluded = []
    for h, entries in candidates.items():
        reason = 'reserved' if h in held else 'split or label conflict' if len({e[:2] for e in entries}) > 1 else ''
        if reason:
            excluded.extend((h,reason,s,c,str(f)) for s,c,f,n in entries)
            continue
        # Preserve deliberate field weighting once per unique crop.
        entries.sort(key=lambda e: not e[3].startswith('r3_'))
        limit = 3 if entries[0][0]=='train' and entries[0][3].startswith(('field_','r3_')) else 1
        for s,c,f,n in entries[:limit]:
            plan.append((h,f,Path('data') / s / c / n))
    OUT.mkdir(parents=True,exist_ok=False)
    for name,header,records in [('labels','uid visit split previous grade sha256',changes),
                                ('excluded','sha256 reason split class source',excluded),
                                ('manifest','sha256 source destination',plan)]:
        with (OUT / (name+'.csv')).open('x',newline='') as stream:
            writer = csv.writer(stream)
            writer.writerow(header.split())
            writer.writerows(records)
    for h,f,rel in plan:
        dest = OUT / rel
        dest.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(f,dest)
        if digest(dest) != h:
            raise IOError(dest)
    if len(list(OUT.glob('data/*/*/*.png'))) != len(plan):
        raise ValueError('Destination collision')
    print('Previous labels for pass4 positives', Counter((s,c) for u,v,s,c,g,h in changes if g.startswith('diseased')))
    print('Excluded',Counter(r[1] for r in excluded))
    for split in ['train','val']:
        files = [(h,p) for h,f,p in plan if p.parts[1]==split]
        print(split,len(files),'unique',len(set(h for h,p in files)),Counter(p.parent.name for h,p in files))

if __name__ == '__main__':
    prepare()
