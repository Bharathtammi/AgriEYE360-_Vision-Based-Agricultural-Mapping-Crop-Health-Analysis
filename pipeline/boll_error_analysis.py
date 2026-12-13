"""
WHERE does the active boll detector (YOLO11n, 3x3 grid, cut-off 0.25) fail?  Test pictures, CLEAR bolls only:
hidden/unclear bolls (ignore zones) and bolls smaller than MIN_PX (1440 frame) count neither way.

  python boll_error_analysis.py        -> agrieye_output/boll_detector/error_analysis/ (report.txt + example sheets)

Missed bolls, split by WHY:  box found but badly sized (overlap 0.3-0.5) | found but confidence too low (0.05-0.25) |
                             found with the wrong class | not found at all
Wrong boxes, split by WHAT:  loose second box on a real boll | on a hidden/tiny boll | on background
Each split also by boll size, date, open/closed. Example sheets show the crops.
"""
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image, ImageDraw

import train_visit as T
import eval_roboflow_detect as E

V = T.HOME / "data_native"
IM = V / "test" / "images"
OUT = T.HOME / "error_analysis"
CONF, LOW, MIN_PX = 0.25, 0.05, 24
SIZES = [(24, 40), (40, 80), (80, 2000)]


def side(b):
    return max(b[2] - b[0], b[3] - b[1])


def sbin(b):
    s = side(b)
    return next(f"{a}-{z} px" if z < 2000 else f">{a} px" for a, z in SIZES if a <= s < z)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    g = T.gts(IM)
    P = T.predict(V / "runs" / "y11", IM, 800, False, False, 3)
    fair = {k for k in g if not k.startswith("P01_2026-07-31")}
    miss, wrong, hits = [], [], []
    for k in sorted(g):
        clear = [(c, b) for c, b, *ig in g[k] if not (ig and ig[0]) and side(b) >= MIN_PX]
        skip = [b for c, b, *ig in g[k] if (ig and ig[0]) or side(b) < MIN_PX]
        pr = [x for x in P.get(k, []) if x[1] >= LOW]
        sure = sorted([x for x in pr if x[1] >= CONF], key=lambda x: -x[1])
        used = [False] * len(clear)
        for c, s, b in sure:
            best, bi = 0, -1
            for i, (gc, gb) in enumerate(clear):
                if not used[i] and E.iou(b, gb) > best:
                    best, bi = E.iou(b, gb), i
            if best >= 0.5 and clear[bi][0] == c:
                used[bi] = True; hits.append((k, clear[bi]))
                continue
            if best >= 0.5:
                continue                                  # wrong class: counted on the missed side
            if any(E.iou(b, z) >= 0.3 or (z[0] <= (b[0] + b[2]) / 2 <= z[2] and z[1] <= (b[1] + b[3]) / 2 <= z[3]) for z in skip):
                why = "on a hidden or tiny boll (not counted)"
            elif max([E.iou(b, gb) for _, gb in clear] + [0]) >= 0.1:
                why = "loose / second box on a real boll"
            elif side(b) < MIN_PX:
                why = "tiny box on background"
            else:
                why = "on background (leaf, sky, stem...)"
            wrong.append(dict(pic=k, box=b, cls=c, conf=s, why=why))
        for i, (gc, gb) in enumerate(clear):
            if used[i]:
                continue
            ious = [(E.iou(gb, b), c, s) for c, s, b in pr]
            sure_same = [x for x in ious if x[2] >= CONF]
            if any(i_ >= 0.5 and c != gc for i_, c, s in sure_same):
                why = "found, but called the wrong class"
            elif any(0.3 <= i_ < 0.5 for i_, c, s in sure_same):
                why = "found, but box badly sized (overlap 0.3-0.5)"
            elif any(i_ >= 0.5 for i_, c, s in ious):
                why = "found, but confidence too low (0.05-0.25)"
            else:
                why = "not found at all"
            miss.append(dict(pic=k, box=gb, cls=gc, why=why))
    L = []
    for title, keep in (("FAIR 12 pictures", fair), ("ALL 16 pictures", set(g))):
        m = [x for x in miss if x["pic"] in keep]; w = [x for x in wrong if x["pic"] in keep]
        h = [x for x in hits if x[0] in keep]
        n = len(m) + len(h)
        L += [f"===== {title}: {n} CLEAR bolls (>= {MIN_PX} px, hidden ones left out) - found right {len(h)} "
              f"({100 * len(h) / n:.0f}%), missed {len(m)}, wrong boxes {len(w)}", ""]
        for cn, c in (("open", 0), ("closed", 1)):
            hc = sum(x[1][0] == c for x in h); mc = sum(x["cls"] == c for x in m)
            L.append(f"  {cn:<7} {hc}/{hc + mc} found ({100 * hc / max(1, hc + mc):.0f}%)")
        L.append("  by size:")
        for a, z in SIZES:
            lab = f"{a}-{z} px" if z < 2000 else f">{a} px"
            hc = sum(sbin(x[1][1]) == lab for x in h); mc = sum(sbin(x["box"]) == lab for x in m)
            L.append(f"    {lab:<10} {hc}/{hc + mc} found ({100 * hc / max(1, hc + mc):.0f}%)")
        L.append("  by date:")
        for d in sorted({x[0].split("_")[1] for x in h} | {x["pic"].split("_")[1] for x in m}):
            hc = sum(x[0].split("_")[1] == d for x in h); mc = sum(x["pic"].split("_")[1] == d for x in m)
            L.append(f"    {d}  {hc}/{hc + mc} found ({100 * hc / max(1, hc + mc):.0f}%)")
        L.append("  WHY MISSED:")
        for why, v in Counter(x["why"] for x in m).most_common():
            o = sum(x["why"] == why and x["cls"] == 0 for x in m)
            L.append(f"    {v:>4}  {why}   (open {o}, closed {v - o})")
        L.append("  WRONG BOXES:")
        for why, v in Counter(x["why"] for x in w).most_common():
            L.append(f"    {v:>4}  {why}")
        L.append("")
    L += counting_rule(g, P, fair)
    txt = "\n".join(L); print(txt)
    (OUT / "report.txt").write_text(txt, encoding="utf-8")
    sheet([x for x in miss if x["pic"] in fair], "missed", lambda x: f"{'open' if x['cls'] == 0 else 'closed'}: {x['why'].split(',')[-1].strip()[:28]}")
    sheet([x for x in wrong if x["pic"] in fair and not x["why"].startswith("on a hidden")], "wrong",
          lambda x: f"{x['conf']:.2f} {x['why'][:30]}")


def counting_rule(g, P, fair):
    """COUNTING rule: a box counts as a boll when its CENTRE lies inside a clear hand box of the same class
    (one box per boll). Box size does not matter - fair for counting bolls (growth.csv), which is what we use."""
    L = ["===== COUNTING RULE (box centre inside the boll, same class; box size ignored) vs STRICT (overlap 0.5)", ""]
    for title, keep in (("FAIR 12 pictures", fair), ("ALL 16 pictures", set(g))):
        R = {"strict": {0: [0, 0], 1: [0, 0]}, "centre": {0: [0, 0], 1: [0, 0]}}; bg = 0
        for k in sorted(keep):
            clear = [(c, b) for c, b, *ig in g[k] if not (ig and ig[0]) and side(b) >= MIN_PX]
            skip = [b for c, b, *ig in g[k] if (ig and ig[0]) or side(b) < MIN_PX]
            sure = sorted([x for x in P.get(k, []) if x[1] >= CONF], key=lambda x: -x[1])
            for rule in R:
                used = [False] * len(clear)
                for c, s, b in sure:
                    cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
                    if rule == "strict":
                        cand = [(E.iou(b, gb), i) for i, (gc, gb) in enumerate(clear) if not used[i] and gc == c]
                        cand = [x for x in cand if x[0] >= 0.5]
                    else:
                        cand = [(-((cx - (gb[0] + gb[2]) / 2) ** 2 + (cy - (gb[1] + gb[3]) / 2) ** 2), i)
                                for i, (gc, gb) in enumerate(clear)
                                if not used[i] and gc == c and gb[0] <= cx <= gb[2] and gb[1] <= cy <= gb[3]]
                    if cand:
                        used[max(cand)[1]] = True
                    elif rule == "centre" and not any(gb[0] <= cx <= gb[2] and gb[1] <= cy <= gb[3] for _, gb in clear) \
                            and not any(z[0] <= cx <= z[2] and z[1] <= cy <= z[3] or E.iou(b, z) >= 0.3 for z in skip):
                        bg += 1
                for i, (gc, gb) in enumerate(clear):
                    R[rule][gc][1] += 1; R[rule][gc][0] += used[i]
        L.append(f"  {title}")
        for rule, r in R.items():
            t = r[0][0] + r[1][0], r[0][1] + r[1][1]
            L.append(f"    {rule:<7} found {t[0]}/{t[1]} ({100 * t[0] / t[1]:.0f}%)   open {r[0][0]}/{r[0][1]} "
                     f"({100 * r[0][0] / max(1, r[0][1]):.0f}%)   closed {r[1][0]}/{r[1][1]} ({100 * r[1][0] / max(1, r[1][1]):.0f}%)")
        L += [f"    boxes on background (centre not on any boll, hidden or tiny one): {bg}", ""]
    return L


def sheet(items, name, cap, n=48):
    items = sorted(items, key=lambda x: x["why"])[:n]
    W = 200; cols = 8; rows = (len(items) + cols - 1) // cols
    S = Image.new("RGB", (cols * W, max(1, rows) * (W + 18)), "white"); d = ImageDraw.Draw(S); ims = {}
    for i, x in enumerate(items):
        if x["pic"] not in ims:
            ims.clear(); ims[x["pic"]] = Image.open(IM / f"{x['pic']}.jpg").convert("RGB")
        im = ims[x["pic"]]; k = im.width / 1440
        x1, y1, x2, y2 = [v * k for v in x["box"]]; r = max(x2 - x1, y2 - y1) * 1.3 + 20 * k
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        cr = im.crop((int(cx - r), int(cy - r), int(cx + r), int(cy + r)))
        ImageDraw.Draw(cr).rectangle((x1 - cx + r, y1 - cy + r, x2 - cx + r, y2 - cy + r), outline=(255, 230, 0), width=max(2, int(2 * k)))
        cr = cr.resize((W - 4, W - 4))
        S.paste(cr, ((i % cols) * W + 2, (i // cols) * (W + 18) + 18))
        d.text(((i % cols) * W + 3, (i // cols) * (W + 18) + 3), cap(x), fill="black")
    S.save(OUT / f"{name}_examples.jpg", quality=88)


if __name__ == "__main__":
    main()
