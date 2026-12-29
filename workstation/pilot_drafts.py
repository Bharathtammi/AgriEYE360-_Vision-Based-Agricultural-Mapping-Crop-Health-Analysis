"""Select a stratified training pilot without inspecting model scores."""
from lesion_pilot import *
import cv2 as cv
import numpy as np
import random

def choose(records):
    rng=random.Random(360)
    visits=Counter()
    ids=[]
    for grade,n in [('diseased_critical',5),('diseased_moderate',6),('diseased_mild',8),('healthy',6)]:
        pool=[u for u,r in records.items() if r['split']=='train' and r['grade']==grade]
        rng.shuffle(pool)
        for _ in range(n):
            u=min(pool,key=lambda k:visits[records[k]['visit']])
            pool.remove(u);ids.append(u);visits[records[u]['visit']]+=1
    rng.shuffle(ids)
    return ids

def suggest(uid):
    f=OUT.parent/'spot_proposals_v4'
    if digest(f/'original'/f'train_{uid}.png')!=digest(FIELD/'crops'/f'{uid}.png'):
        raise ValueError(uid)
    m=cv.imread(str(f/'mask'/f'train_{uid}.png'),0)
    h,w=m.shape
    # Upscale nearest-neighbour so tiny regions have nonzero contour area.
    contours,_=cv.findContours(cv.resize(m,None,fx=4,fy=4,interpolation=cv.INTER_NEAREST),cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)
    result=[]
    for c in sorted(contours,key=cv.contourArea,reverse=True):
        if cv.contourArea(c)<16: continue
        p=((cv.approxPolyDP(c,1.6,True).reshape(-1,2)+.5)/[4*w,4*h]).round(7).tolist()
        try: encode([p])
        except ValueError: continue
        result.append(p)
    return result[:8]
