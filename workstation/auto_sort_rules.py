import json, random
from PIL import Image, ImageDraw
D=r"C:/AgriEYE/disease_autolabel/recheck/"
it=json.load(open(D+"items.json")); F=json.load(open(D+"features.json"))
def rule(f):
    if f is None: return None
    if f["glare"]>0.4: return "remove"
    if f["elong"]>40 and f["fill"]<0.35: return "not_leaf"
    if f["tan"]>0.7 and f["edge"]>42: return "dry_crumpled"
    if f["yellow"]>0.85 and f["Sm"]>140: return "yellow_nospots"
    if f["purple"]>0.7 or (f["brown"]>0.8 and f["tan"]<0.3): return "colour_cast"
    return None
sug={x["id"]:rule(f) for x,f in zip(it,F)}
import collections as C
print(C.Counter(v for v in sug.values() if v))
print("changes vs current label:",C.Counter((x["label"],sug[x["id"]]) for x in it if sug[x["id"]] and sug[x["id"]]!=x["label"]).most_common(12))
random.seed(1); S=110
for cls in ("remove","not_leaf","dry_crumpled","yellow_nospots","colour_cast"):
    ids=[i for i,v in sug.items() if v==cls]; ids=random.sample(ids,min(30,len(ids)))
    out=Image.new("RGB",(10*S,3*S),"white")
    for k,i in enumerate(ids):
        im=Image.open(D+f"crops/{i}.png").convert("RGB"); im.thumbnail((S-4,S-4)); out.paste(im,((k%10)*S,(k//10)*S))
    out.save(rf"C:/Users/Bharath/AppData/Local/Temp/claude/s/377448420237/scratchpad/rule_{cls}.png")
json.dump(sug,open(D+"suggested.json","w"))
