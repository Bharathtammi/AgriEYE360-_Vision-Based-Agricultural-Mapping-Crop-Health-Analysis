"""Compare the saved best checkpoint against fixed v2 calls on final field labels."""
from collections import Counter
import csv
from pathlib import Path
import sys
from ultralytics import YOLO
from prepare_disease_pass4 import OUT, FIELD

def report(root):
    with (OUT/'diagnosis.csv').open() as stream:
        rows=list(csv.DictReader(stream))
    model=YOLO(str(root/'candidate/weights/best.pt'))
    files=[str(FIELD/'crops'/(r['uid']+'.png')) for r in rows]
    d=next(k for k,v in model.names.items() if v=='diseased')
    for row,result in zip(rows,model.predict(files,device=0,imgsz=320,verbose=False),strict=True):
        row['candidate']=model.names[result.probs.top1]
        row['candidate_p']=round(float(result.probs.data[d]),5)
    with (root/'field_comparison.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    for split in ['val','test']:
        for key in ['v2','candidate']:
            subset=[r for r in rows if r['split']==split]
            print(split,key,Counter(r['grade'] for r in subset if r[key]=='diseased'))
            print('Missed as',Counter(r[key] for r in subset if r['grade'].startswith('diseased') and r[key]!='diseased'))

if __name__=='__main__':
    report(Path(sys.argv[1]))
