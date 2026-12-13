"""
LABELLING PROBLEMS overview of data_native (train + valid + test) - view only, changes nothing.

Compares the hand labels with the active detector (y11, cached predictions >= 0.1) and the box rule:
  A pieces    : 2+ touching hand boxes of the same class (one boll boxed in pieces?)
  B too_small : a hand box inside a much bigger confident model box of the same class (box covers part of the boll?)
  C missing   : a confident model box (>= 0.6) with no hand label and no ignore zone (a boll nobody labelled?)
  D class     : a confident model box (>= 0.6) of the OTHER class on a hand box (open/closed mixed up?)
  E unseen    : a hand box the model does not see at all (< 0.1) (wrong label, or a hard boll?)
  F grey      : a hand box on a grey-painted patch (hidden boll painted out, but its label was kept)
Only bolls >= 40 px (1440 view). Note: the model learned the TRAIN labels, so train shows fewer problems than they have.

  python label_problems.py   -> agrieye_output/boll_review/label_problems/index.html
"""
import json

import numpy as np
from collections import Counter
from pathlib import Path

from PIL import Image, ImageDraw

import train_visit as T
import eval_roboflow_detect as E

ROOT = Path(__file__).resolve().parent
V = T.HOME / "data_native"
PRED = ROOT / "agrieye_output" / "boll_review" / "open_rule_2" / "predictions.json"
OUT = ROOT / "agrieye_output" / "boll_review" / "label_problems"
MIN_PX, SURE, EXAMPLES = 40, 0.6, 30
NAMES = {0: "open", 1: "closed"}
KINDS = {
    "pieces": "A. One boll boxed in pieces? (2+ touching hand boxes, same class)",
    "too_small": "B. Hand box covers only part of the boll? (model sees a much bigger boll)",
    "missing": "C. Boll with no label? (model is sure, nobody labelled it)",
    "class": "D. Open / closed mixed up? (model is sure it is the other class)",
    "unseen": "E. Label the model does not see at all (wrong label, or a very hard boll?)",
    "grey": "F. Label on a GREY patch (the hidden boll was painted out but its label kept - teaches 'grey = boll')",
}


def side(b):
    return max(b[2] - b[0], b[3] - b[1])


def area(b):
    return max(0, b[2] - b[0]) * max(0, b[3] - b[1])


def inside(a, b):
    iw = max(0, min(a[2], b[2]) - max(a[0], b[0])); ih = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return iw * ih / max(1e-6, area(a))


def touch(a, b, pad=0.15):
    p = pad * max(side(a), side(b))
    return not (a[2] + p < b[0] or b[2] + p < a[0] or a[3] + p < b[1] or b[3] + p < a[1])


def find():
    P = json.loads(PRED.read_text(encoding="utf-8"))
    items = []
    for s in ("train", "valid", "test"):
        for img in sorted((V / s / "images").glob("*.jpg")):
            g = E.ground_truth(V / s / "labels" / f"{img.stem}.txt", 1440, 1440)
            igf = V / s / "ignore" / f"{img.stem}.txt"
            ig = [b for _, b in E.ground_truth(igf, 1440, 1440)] if igf.exists() else []
            pr = [(c, sc, b) for c, sc, b in P.get(f"{s}/{img.name}", [])]
            base = dict(split=s, view=img.name)
            arr = None
            for c, b in g:                                   # F grey: >= half of the box is the grey paint (114)
                if arr is None:
                    im = Image.open(img).convert("RGB"); arr = np.asarray(im).astype(int); kk = im.width / 1440
                x1, y1, x2, y2 = [int(v * kk) for v in b]; p = arr[max(0, y1):y2, max(0, x1):x2]
                if p.size and (np.abs(p - 114).max(axis=2) <= 6).mean() >= 0.5:
                    items.append(dict(base, kind="grey", cls=c, hand=[b], model=[],
                                      why=f"{NAMES[c]} hand box on a grey patch ({side(b):.0f} px)"))
            # A pieces: groups of touching same-class boxes whose union is not much bigger than the biggest piece
            for cl in (0, 1):
                gs = [b for c, b in g if c == cl]
                groups = []
                for b in gs:
                    hit = [G for G in groups if any(touch(b, q) for q in G)]
                    groups = [G for G in groups if G not in hit] + [[b] + [q for G in hit for q in G]]
                for G in groups:
                    u = [min(b[0] for b in G), min(b[1] for b in G), max(b[2] for b in G), max(b[3] for b in G)]
                    if len(G) >= 2 and side(u) >= MIN_PX and side(u) <= 2.5 * max(side(b) for b in G):
                        items.append(dict(base, kind="pieces", cls=cl, hand=G, model=[],
                                          why=f"{len(G)} touching {NAMES[cl]} hand boxes"))
            for c, b in g:
                if side(b) < MIN_PX:
                    continue
                # B too small
                big = [(sc, pb) for pc, sc, pb in pr if pc == c and sc >= 0.4 and inside(b, pb) >= 0.8 and area(pb) >= 2.5 * area(b)]
                if big:
                    sc, pb = max(big)
                    items.append(dict(base, kind="too_small", cls=c, hand=[b], model=[pb],
                                      why=f"{NAMES[c]} hand box is {area(pb) / area(b):.1f}x smaller than the model's box ({100 * sc:.0f}%)"))
                # D class mix-up
                oth = [(sc, pb) for pc, sc, pb in pr if pc != c and sc >= SURE and E.iou(b, pb) >= 0.5]
                if oth and not any(pc == c and sc >= 0.3 and E.iou(b, pb) >= 0.5 for pc, sc, pb in pr):
                    sc, pb = max(oth)
                    items.append(dict(base, kind="class", cls=c, hand=[b], model=[pb],
                                      why=f"hand label {NAMES[c].upper()}, model sure it is {NAMES[1 - c].upper()} ({100 * sc:.0f}%)"))
                # E unseen
                if not any(E.iou(b, pb) >= 0.3 or inside(pb, b) >= 0.7 for _, _, pb in pr):
                    items.append(dict(base, kind="unseen", cls=c, hand=[b], model=[],
                                      why=f"{NAMES[c]} hand box, the model sees nothing here"))
            # C missing
            for pc, sc, pb in pr:
                if sc < SURE or side(pb) < MIN_PX:
                    continue
                cx, cy = (pb[0] + pb[2]) / 2, (pb[1] + pb[3]) / 2
                if any(E.iou(pb, b) >= 0.2 or b[0] <= cx <= b[2] and b[1] <= cy <= b[3] for _, b in g):
                    continue
                if any(z[0] <= cx <= z[2] and z[1] <= cy <= z[3] for z in ig):
                    continue
                items.append(dict(base, kind="missing", cls=pc, hand=[], model=[pb],
                                  why=f"model sure: {NAMES[pc].upper()} ({100 * sc:.0f}%), no hand label"))
    return items


def card(it, i, all_hand):
    im = Image.open(V / it["split"] / "images" / it["view"]).convert("RGB"); k = im.width / 1440
    bs = it["hand"] + it["model"]
    u = [min(b[0] for b in bs), min(b[1] for b in bs), max(b[2] for b in bs), max(b[3] for b in bs)]
    r = (side(u) * 0.9 + 30) * k; cx, cy = (u[0] + u[2]) / 2 * k, (u[1] + u[3]) / 2 * k
    fr = (int(max(0, cx - r)), int(max(0, cy - r)), int(min(im.width, cx + r)), int(min(im.height, cy + r)))
    cr = im.crop(fr); d = ImageDraw.Draw(cr); w = max(3, int(2 * k))
    box = lambda b: [b[0] * k - fr[0], b[1] * k - fr[1], b[2] * k - fr[0], b[3] * k - fr[1]]
    for c, b in all_hand:                                   # other hand labels: thin
        d.rectangle(box(b), outline=(0, 200, 0) if c == 0 else (0, 120, 255), width=max(1, w // 3))
    for b in it["hand"]:
        d.rectangle(box(b), outline=(0, 230, 0) if it["cls"] == 0 else (0, 120, 255), width=w)
    for b in it["model"]:
        d.rectangle(box(b), outline=(255, 40, 40), width=w)
    cr.thumbnail((300, 300)); cr.save(OUT / "img" / f"{i}.jpg", quality=86)


def main():
    (OUT / "img").mkdir(parents=True, exist_ok=True)
    items = find()
    cnt = Counter((x["kind"], x["split"]) for x in items)
    html = ["<!doctype html><html><head><meta charset='utf-8'><title>Labelling problems</title><style>"
            "body{font-family:Arial,sans-serif;margin:16px;background:#f4f4f4}table{border-collapse:collapse;background:#fff}"
            "td,th{border:1px solid #ccc;padding:4px 10px;text-align:right}td:first-child{text-align:left}"
            ".g{display:flex;flex-wrap:wrap;gap:8px}.c{background:#fff;padding:6px;border-radius:6px;width:300px;font-size:12px}"
            "h2{margin-top:28px}</style></head><body><h1>What is going wrong in the boll labels</h1>"
            "<p>Boxes: <b style='color:#0a0'>green = hand label OPEN</b>, <b style='color:#07f'>blue = hand label CLOSED</b> "
            "(thick = the label this card is about, thin = other labels), <b style='color:#e22'>red = model (y11)</b>. "
            f"Only bolls &ge; {MIN_PX} px. View only - nothing is changed.</p>"
            "<p>Note: the model was trained on the TRAIN labels, so it copies their mistakes - train shows fewer problems than it really has.</p>"
            "<table><tr><th>problem</th><th>train</th><th>valid</th><th>test</th><th>total</th></tr>"]
    for k, t in KINDS.items():
        n = [cnt[(k, s)] for s in ("train", "valid", "test")]
        html.append(f"<tr><td><a href='#{k}'>{t}</a></td>" + "".join(f"<td>{v}</td>" for v in n) + f"<td><b>{sum(n)}</b></td></tr>")
    html.append("</table>")
    n = 0
    for k, t in KINDS.items():
        xs = [x for x in items if x["kind"] == k]
        xs = sorted(xs, key=lambda x: -side([min(b[0] for b in x["hand"] + x["model"]), min(b[1] for b in x["hand"] + x["model"]),
                                             max(b[2] for b in x["hand"] + x["model"]), max(b[3] for b in x["hand"] + x["model"])]))
        html.append(f"<h2 id='{k}'>{t}: {len(xs)} (biggest {min(EXAMPLES, len(xs))} shown)</h2><div class='g'>")
        for x in xs[:EXAMPLES]:
            g = E.ground_truth(V / x["split"] / "labels" / f"{Path(x['view']).stem}.txt", 1440, 1440)
            card(x, n, g)
            html.append(f"<div class='c'><img src='img/{n}.jpg'><br>{x['split']} / {x['view']}<br>{x['why']}</div>")
            n += 1
        html.append("</div>")
    (OUT / "index.html").write_text("\n".join(html) + "</body></html>", encoding="utf-8")
    (OUT / "items.json").write_text(json.dumps(items), encoding="utf-8")
    for k in KINDS:
        print(k, [cnt[(k, s)] for s in ("train", "valid", "test")])
    print("Open:", OUT / "index.html")


if __name__ == "__main__":
    main()
