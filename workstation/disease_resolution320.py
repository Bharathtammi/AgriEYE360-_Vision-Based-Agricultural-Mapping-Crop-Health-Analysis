"""Read-only baseline by default. Explicit train creates an isolated 320 px run."""
import argparse
import csv
import hashlib
import json
import shutil
from collections import Counter
from datetime import datetime
from pathlib import Path

import train_disease_v2ext2 as prior

def audit():
    splits = {s: prior.DATA / s for s in ('train', 'val')}
    splits.update({s: prior.TESTS / s for s, _, _ in prior.TEST_SETS})
    seen = {}
    overlaps = []
    for split, folder in splits.items():
        files = sorted(folder.glob('*/*.png'))
        if not files:
            raise ValueError(folder)
        print(split, len(files), Counter(f.parent.name for f in files))
        for f in files:
            key = hashlib.sha256(f.read_bytes()).digest()
            old = seen.setdefault(key, (split, f))
            if old[0] != split:
                overlaps.append((str(old[1]), str(f)))
    print('Cross-split identical files', len(overlaps), overlaps)
    overlaps = [pair for pair in overlaps if any(Path(p).is_relative_to(prior.DATA) for p in pair)]
    field = prior.W / 'field_labels'
    groups = json.loads((prior.W / 'dataset_cls_field3/split_groups.json').read_text())
    items = {i['uid']: i for i in json.loads((field / 'items.json').read_text())}
    severity = {}
    final = {}
    with (field / 'answers/answers_page1_pass4.csv').open() as src:
        for row in csv.DictReader(src):
            uid = int(row['uid'])
            item = items[uid]
            group = item['plant'] + '|' + item['date']
            if groups.get(group) == 'test' and row['answer'] != 'unsure':
                crop = field / 'crops' / f'{uid}.png'
                original = seen.get(hashlib.sha256(crop.read_bytes()).digest())
                if original and original[0] in ('train', 'val'):
                    raise ValueError((crop, original))
                final[crop] = row['answer']
            severity.setdefault(groups.get(group, 'unknown'), Counter())[row['answer']] += 1
    print('Page 1 pass 4 human labels by visit split', severity)
    splits['pass4_test'] = final
    return splits, overlaps

def evaluate(path, size, splits, threshold=0.5):
    from ultralytics import YOLO
    model = YOLO(str(path))
    disease = next(k for k,v in model.names.items() if v == 'diseased')
    print(path, size, model.names)
    if len(model.names) == 2:
        print('Disease threshold', threshold)
    for split, folder in splits.items():
        if split == 'train':
            continue
        graded = split == 'pass4_test'
        files = sorted(folder if graded else folder.glob('*/*.png'))
        grades = Counter()
        counts = Counter()
        for start in range(0, len(files), 32):
            batch = files[start:start+32]
            results = model.predict(list(map(str,batch)), device=0, imgsz=size, verbose=False)
            for f, r in zip(batch, results, strict=True):
                call = float(r.probs.data[disease]) >= threshold if len(model.names)==2 else r.probs.top1 == disease
                label = folder[f] if graded else f.parent.name
                counts[label.startswith('diseased'), call] += 1
                if graded:
                    grades[label, call] += 1
        if graded:
            print('Disease calls by final grade', grades)
        tp, fp, fn = counts[True,True], counts[False,True], counts[True,False]
        print(split, 'precision', f'{tp}/{tp+fp}', 'recall', f'{tp}/{tp+fn}' if tp+fn else 'N/A', 'false positives', fp)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['audit','active','baseline','train','validate'], default='audit', nargs='?')
    parser.add_argument('--weights', type=Path)
    parser.add_argument('--pass4', action='store_true', help='Use verified pass 4 review dataset')
    args = parser.parse_args()
    if args.pass4:
        from prepare_disease_pass4 import OUT, digest
        prior.DATA = OUT / 'data'
        with (OUT / 'manifest.csv').open() as stream:
            expected = {OUT / r['destination']: r['sha256'] for r in csv.DictReader(stream)}
        if not expected or expected != {p: digest(p) for p in prior.DATA.glob('*/*/*.png')}:
            raise ValueError('Pass 4 dataset differs from manifest')
        print('Verified', prior.DATA)
    splits, overlaps = audit()
    if args.action == 'active':
        evaluate(prior.V2, 224, splits, threshold=0.6)
    elif args.action == 'baseline':
        for path in (prior.V2, prior.V2EXT, prior.RUN / 'weights/best.pt'):
            evaluate(path, 224, splits)
    elif args.action == 'validate':
        if not args.weights or not args.weights.is_file():
            parser.error('Supply --weights for the 320 px candidate')
        evaluate(args.weights, 320, splits)
    elif args.action == 'train':
        if overlaps:
            raise ValueError('Review split overlap before training')
        from ultralytics import YOLO
        root = prior.W / 'experiments' / datetime.now().strftime('resolution320_%Y%m%d_%H%M%S')
        root.mkdir(parents=True, exist_ok=False)
        if args.pass4:
            shutil.copyfile(OUT / 'manifest.csv', root / 'pass4_manifest.csv')
        for split in ('train','val'):
            shutil.copytree(splits[split], root / 'data' / split, ignore=shutil.ignore_patterns('*.cache'))
        model = YOLO(str(prior.V2))
        model.train(data=str(root / 'data'), epochs=60, imgsz=320, batch=32, device=0,
                    workers=2, patience=15, project=str(root), name='candidate', seed=0)
        evaluate(Path(model.trainer.best), 320, splits)

if __name__ == '__main__':
    main()
