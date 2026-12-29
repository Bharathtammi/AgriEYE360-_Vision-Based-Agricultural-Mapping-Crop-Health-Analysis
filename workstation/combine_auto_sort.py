"""
Final auto-sort suggestions for the re-check page (17 Dec 2026): CLIP where it worked on the sample sheets,
colour/shape rules (auto_sort_rules.py) where CLIP did not.
  dry_crumpled : CLIP dry >= 0.7, or the strict tan+texture rule
  remove       : glare pixel share > 0.4, or CLIP glare >= 0.85 with glare pixels > 0.15
  not_leaf     : thin-shape rule (stems, slivers); CLIP 'stem' was useless
  colour_cast  : CLIP purple/brown >= 0.7, or the purple/brown pixel rule; never replaces diseased; cast, dry and yellow never replace not_leaf
  yellow       : strict yellow rule
  C:\\AgriEYE\\.venv\\Scripts\\python.exe C:\\AgriEYE\\combine_auto_sort.py   (then apply_auto_sort.py)
"""
import json
from collections import Counter
D = r"C:/AgriEYE/disease_autolabel/recheck/"
items = json.load(open(D + "items.json")); F = json.load(open(D + "features.json"))
clipS = json.load(open(D + "clip_scores.json")); rule = json.load(open(D + "suggested.json"))
sug = {}
for it, f in zip(items, F):
    i = str(it["id"]); c = clipS[i]; r = rule.get(i); s = None
    if f is not None:
        if f["glare"] > 0.4 or (c["glare"] >= 0.85 and f["glare"] > 0.15): s = "remove"
        elif r == "not_leaf": s = "not_leaf"
        elif it["label"] == "not_leaf": s = None                     # the user's not-a-leaf answers win
        elif c["dry_crumpled"] >= 0.7 or r == "dry_crumpled": s = "dry_crumpled"
        elif r == "yellow_nospots": s = "yellow_nospots"
        elif (c["colour_cast"] >= 0.7 or r == "colour_cast") and it["label"] != "diseased": s = "colour_cast"
    sug[i] = s
json.dump(sug, open(D + "suggested.json", "w"))
print(Counter(v for v in sug.values() if v))
print(Counter((it["label"], sug[str(it["id"])]) for it in items if sug[str(it["id"])] and sug[str(it["id"])] != it["label"]).most_common(15))
