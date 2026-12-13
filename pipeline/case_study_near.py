"""
CASE STUDY of every near-boll mistake of the active detector (y11) on the test + valid pictures, with the counting rule
of agrieye.py (box >= 90 px, conf >= 0.25, weak 2nd boxes removed, box centre inside the boll, same class).

Each mistake gets a picture and a measured cause:
  MISSED bolls (hand label >= 90 px, not counted):
    wrong_class : the model sees it (>= 0.25) but calls it the other class
    small_box   : the model finds it (>= 0.25, centre inside) but its box is < 90 px -> dropped by the size rule
    weak        : the model's best box on it is 0.10-0.25 (just under the cut-off)
    unseen      : < 0.10 - the model does not see it
    + tile_edge : the boll does not fit inside any one of the 3x3 tiles (it is always cut by a tile edge)
  WRONG boxes (counted, not a hand near boll):
    second_box  : on a near boll that is already counted (a 2nd box / part of the boll)
    wrong_class : on a near boll of the other class
    small_boll  : on a hand boll under 90 px (the model draws it bigger than the hand box)
    not_boll    : no hand label there (leaf, sky, ...)

  python case_study_near.py   -> agrieye_output/boll_detector/case_study/index.html (+ cases.csv)
View only, no training.
"""
import csv
import html
from collections import Counter
from pathlib import Path

from PIL import Image, ImageDraw

import train_visit as T
import eval_roboflow_detect as E

ROOT = Path(__file__).resolve().parent
V = T.HOME / "data_native"
OUT = ROOT / "agrieye_output" / "boll_detector" / "case_study"
NEAR, CUT = 90, 0.25
N = {0: "open", 1: "closed"}
TILE = 576; STARTS = (0, 432, 864)      # 3x3 grid in the 1440 view (40 % tiles)


def side(b):
    return max(b[2] - b[0], b[3] - b[1])


def centre_in(p, b):
    cx, cy = (p[0] + p[2]) / 2, (p[1] + p[3]) / 2
    return b[0] <= cx <= b[2] and b[1] <= cy <= b[3]


def fits_tile(b, m=4):
    ok = lambda a1, a2: any(t + m <= a1 and a2 <= t + TILE - m or (t == 0 and a2 <= TILE - m) or (t == 864 and a1 >= 864 + m)
                            for t in STARTS)
    return ok(b[0], b[2]) and ok(b[1], b[3])


def cases():
    out = []
    for s in ("test", "valid"):
        P = T.predict(V / "runs" / "y11", V / s / "images", 800, False, False, 3)
        for f in sorted((V / s / "images").glob("*.jpg")):
            g = E.ground_truth(V / s / "labels" / f"{f.stem}.txt", 1440, 1440)
            igf = V / s / "ignore" / f"{f.stem}.txt"
            ig = [b for _, b in E.ground_truth(igf, 1440, 1440)] if igf.exists() else []
            raw = P.get(f.stem, [])
            kept = T.drop_weak([x for x in raw if x[1] >= CUT])
            counted = sorted([x for x in kept if side(x[2]) >= NEAR], key=lambda x: -x[1])
            near = [(j, c, b) for j, (c, b) in enumerate(g) if side(b) >= NEAR]
            used, wrong = set(), []
            for c, sc, b in counted:                       # same matching as score_near_bolls
                hit = [j for j, gc, gb in near if j not in used and gc == c and centre_in(b, gb)]
                if hit:
                    used.add(hit[0]); continue
                if any(centre_in(b, z) for z in ig) or any(side(gb) < NEAR and centre_in(b, gb) for gc, gb in g):
                    small = [gb for gc, gb in g if side(gb) < NEAR and centre_in(b, gb)]
                    if small:
                        cz = "borderline" if side(small[0]) >= 80 else "small_boll"
                        wrong.append((c, sc, b, cz, f"on a hand {N[c]} boll of {side(small[0]):.0f} px; model box {side(b):.0f} px"))
                    continue
                on = [(j, gc, gb) for j, gc, gb in near if centre_in(b, gb)]
                if on and on[0][1] == c:
                    wrong.append((c, sc, b, "second_box", f"2nd box on a {N[c]} boll already counted"))
                elif on:
                    wrong.append((c, sc, b, "wrong_class", f"model {N[c]} on a hand {N[on[0][1]]} boll"))
                else:
                    wrong.append((c, sc, b, "not_boll", "no hand label here"))
            fair = not f.stem.startswith("P01_2026-07-31")
            for j, c, b in near:
                if j in used:
                    continue
                same = [x for x in raw if x[0] == c and (E.iou(x[2], b) >= 0.3 or centre_in(x[2], b))]
                other = [x for x in raw if x[0] != c and (E.iou(x[2], b) >= 0.3 or centre_in(x[2], b)) and x[1] >= CUT]
                best = max([x[1] for x in same] + [0])
                big = [x for x in same if x[1] >= CUT]
                if other and max(o[1] for o in other) > best:
                    why, cause = f"model says {N[1 - c].upper()} {100 * max(o[1] for o in other):.0f}% (as {N[c]} {100 * best:.0f}%)", "wrong_class"
                elif big and all(side(x[2]) < NEAR for x in big):
                    x = max(big, key=lambda x: x[1])
                    why, cause = f"found {100 * x[1]:.0f}% but its box is only {side(x[2]):.0f} px (< 90)", "small_box"
                elif best >= CUT:
                    why, cause = f"model is sure ({100 * best:.0f}%) but that box covers a neighbouring boll too / is counted for it", "shared_box"
                elif best >= 0.10:
                    why, cause = f"best box only {100 * best:.0f}% (cut-off 25%)", "weak"
                else:
                    why, cause = f"model sees nothing (best {100 * best:.0f}%)", "unseen"
                edge = not fits_tile(b)
                out.append(dict(kind="missed", split=s, fair=fair, view=f.name, cls=N[c], px=round(side(b)), cause=cause,
                                tile_edge=edge, why=why + (" | cut by a tile edge in every tile" if edge else ""),
                                box=list(b), model=[list(x[2]) for x in sorted(same + other, key=lambda x: -x[1])[:3]]))
            for c, sc, b, cause, why in wrong:
                out.append(dict(kind="wrong", split=s, fair=fair, view=f.name, cls=N[c], px=round(side(b)), cause=cause,
                                tile_edge=False, why=f"model {N[c]} {100 * sc:.0f}%: {why}", box=list(b), model=[list(b)]))
    return out


def picture(x, i):
    im = Image.open(V / x["split"] / "images" / x["view"]).convert("RGB"); k = im.width / 1440
    b = x["box"]; r = (side(b) * 1.2 + 50) * k; cx, cy = (b[0] + b[2]) / 2 * k, (b[1] + b[3]) / 2 * k
    fr = (int(max(0, cx - r)), int(max(0, cy - r)), int(min(im.width, cx + r)), int(min(im.height, cy + r)))
    cr = im.crop(fr); d = ImageDraw.Draw(cr); w = max(3, int(2 * k))
    bx = lambda z: [z[0] * k - fr[0], z[1] * k - fr[1], z[2] * k - fr[0], z[3] * k - fr[1]]
    for gc, gb in E.ground_truth(V / x["split"] / "labels" / f"{Path(x['view']).stem}.txt", 1440, 1440):
        d.rectangle(bx(gb), outline=(0, 220, 0) if gc == 0 else (0, 120, 255), width=max(2, w // 2))
    for z in x["model"]:
        d.rectangle(bx(z), outline=(255, 30, 30), width=w)
    for t in STARTS:                                       # tile edges (dotted look: thin yellow)
        for e in (t, t + TILE):
            if 0 < e < 1440:
                d.line([(e * k - fr[0], 0), (e * k - fr[0], cr.height)], fill=(255, 230, 0), width=1)
                d.line([(0, e * k - fr[1]), (cr.width, e * k - fr[1])], fill=(255, 230, 0), width=1)
    cr.thumbnail((320, 320)); cr.save(OUT / "img" / f"{i}.jpg", quality=88)


ACTION = {
    ("missed", "wrong_class"): "Label check + more training examples of this class at this distance (retrain).",
    ("missed", "small_box"): "Model finds it but draws a box on PART of the boll -> whole-boll labels (done today) + retrain; or count boxes 60-90 px whose centre is in a near boll.",
    ("missed", "shared_box"): "One model box spans two touching bolls -> whole-boll labels on touching bolls + retrain.",
    ("missed", "weak"): "Model is unsure -> retrain on the cleaned labels (most likely to fix); lowering the cut-off would add wrong boxes.",
    ("missed", "unseen"): "Model does not know this look (very close / dark / backlit) -> more close-up training photos.",
    ("wrong", "second_box"): "Model boxes part of a boll -> whole-boll labels + retrain.",
    ("wrong", "wrong_class"): "Open/closed confusion (half-open bolls) -> label rule for half-open bolls + retrain.",
    ("wrong", "small_boll"): "Hand box much smaller than the boll the model sees -> check the hand box size.",
    ("wrong", "borderline"): "NOT a mistake: the boll is ~90 px (hand 80-89, model 90-99). Not counted wrong in the score; counted in the field (correct).",
    ("wrong", "not_boll"): "Leaf/sky called a boll -> more 'background' in training (retrain).",
}


def main():
    (OUT / "img").mkdir(parents=True, exist_ok=True)
    xs = cases()
    for i, x in enumerate(xs):
        picture(x, i)
    with open(OUT / "cases.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh); w.writerow(["id", "kind", "split", "fair12", "view", "class", "px", "cause", "tile_edge", "why"])
        for i, x in enumerate(xs):
            w.writerow([i + 1, x["kind"], x["split"], x["fair"], x["view"], x["cls"], x["px"], x["cause"], x["tile_edge"], x["why"]])
    cnt = Counter((x["kind"], x["cause"]) for x in xs)
    H = ["<!doctype html><html><head><meta charset='utf-8'><title>Case study: near-boll mistakes</title><style>"
         "body{font-family:Arial,sans-serif;margin:16px;background:#f4f4f4;max-width:1400px}table{border-collapse:collapse;background:#fff}"
         "td,th{border:1px solid #ccc;padding:5px 9px;vertical-align:top}.g{display:flex;flex-wrap:wrap;gap:8px}"
         ".c{background:#fff;padding:6px;border-radius:6px;width:320px;font-size:12px}h2{margin-top:26px}</style></head><body>",
         "<h1>Case study: every near-boll mistake of the current model (y11)</h1>",
         "<p>Test (16 pictures) + valid (28). Rule: bolls &ge; 90 px, cut-off 25 %. "
         "<b style='color:#e22'>red</b> = model boxes, <b style='color:#0a0'>green</b> = hand OPEN, <b style='color:#07f'>blue</b> = hand CLOSED, "
         "<b style='color:#cb0'>yellow lines</b> = edges of the 3x3 tiles the model looks at.</p>",
         "<table><tr><th>mistake</th><th>cause</th><th>test</th><th>valid</th><th>what to change</th></tr>"]
    for (kind, cause), act in ACTION.items():
        t = sum(1 for x in xs if x["kind"] == kind and x["cause"] == cause and x["split"] == "test")
        v = sum(1 for x in xs if x["kind"] == kind and x["cause"] == cause and x["split"] == "valid")
        if t or v:
            H.append(f"<tr><td>{kind}</td><td><a href='#{kind}_{cause}'>{cause}</a></td><td>{t}</td><td>{v}</td><td>{html.escape(act)}</td></tr>")
    edge = sum(x["tile_edge"] for x in xs if x["kind"] == "missed")
    H.append(f"</table><p>Missed bolls that are cut by a tile edge in every tile: <b>{edge}</b> of {sum(x['kind'] == 'missed' for x in xs)}.</p>")
    for (kind, cause) in ACTION:
        sel = [(i, x) for i, x in enumerate(xs) if x["kind"] == kind and x["cause"] == cause]
        if not sel:
            continue
        H.append(f"<h2 id='{kind}_{cause}'>{kind.upper()} - {cause} ({len(sel)})</h2><div class='g'>")
        for i, x in sel:
            H.append(f"<div class='c'><img src='img/{i}.jpg'><br><b>#{i + 1}</b> {x['split']} / {html.escape(x['view'])}<br>"
                     f"{x['cls']} boll, {x['px']} px<br>{html.escape(x['why'])}</div>")
        H.append("</div>")
    (OUT / "index.html").write_text("\n".join(H) + "</body></html>", encoding="utf-8")
    for k, v in sorted(cnt.items()):
        print(k, v)
    print("tile-edge misses:", edge)
    print("Open:", OUT / "index.html")


if __name__ == "__main__":
    main()
