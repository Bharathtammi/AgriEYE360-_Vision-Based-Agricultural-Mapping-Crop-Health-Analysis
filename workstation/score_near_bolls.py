"""
NEAR-BOLL SCORES of every boll detector in data_native/runs - the counting rule agrieye.py uses (12 Dec 2026):
  a boll counts when the model draws a box >= MIN_PX (1440 px view) at confidence >= CONF whose CENTRE lies inside a
  hand-labelled boll of the same class that is also >= MIN_PX. Smaller (far) bolls and hidden bolls count neither way.

  python score_near_bolls.py        -> agrieye_output/boll_detector/data_native/scores_near_bolls.txt

Weak second boxes on one boll are removed first (train_visit.drop_weak, as in agrieye.py).
Test = 16 pictures (fair 12 = without P01 31 Jul) and valid = 28 pictures. No training.
"""
import json

import train_visit as T

V = T.HOME / "data_native"
MIN_PX, CONF = 90, 0.10      # same cut-off as agrieye.py BOLL_DET_CONF (0.25 until 13 Dec 2026)


def side(b):
    return max(b[2] - b[0], b[3] - b[1])


def score(P, G, keys, conf=CONF):
    R = {0: [0, 0], 1: [0, 0]}; right = wrong = 0
    for k in keys:
        clear = [(c, b) for c, b, *ig in G[k] if not (ig and ig[0]) and side(b) >= MIN_PX]
        skip = [b for c, b, *ig in G[k] if (ig and ig[0]) or side(b) < MIN_PX]
        used = [False] * len(clear)
        for c, s, b in sorted([x for x in T.drop_weak([x for x in P.get(k, []) if x[1] >= conf])
                               if side(x[2]) >= MIN_PX], key=lambda x: -x[1]):
            cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
            hit = [i for i, (gc, gb) in enumerate(clear) if not used[i] and gc == c and gb[0] <= cx <= gb[2] and gb[1] <= cy <= gb[3]]
            if hit:
                used[hit[0]] = True; right += 1
            elif not any(z[0] <= cx <= z[2] and z[1] <= cy <= z[3] for z in skip):
                wrong += 1
        for i, (gc, _) in enumerate(clear):
            R[gc][1] += 1; R[gc][0] += used[i]
    pct = lambda a, n: 100 * a / max(1, n)
    t = R[0][0] + R[1][0], R[0][1] + R[1][1]
    return (f"{pct(*t):>6.0f}%{pct(*R[0]):>7.0f}% ({R[0][0]}/{R[0][1]}){pct(*R[1]):>7.0f}% ({R[1][0]}/{R[1][1]})"
            f"{pct(right, right + wrong):>8.0f}% ({wrong} wrong)")


def main():
    L = [f"NEAR-BOLL SCORES: bolls >= {MIN_PX} px (1440 view), cut-off {CONF}, box centre inside the boll, same class.",
         "found = share of near hand-labelled bolls the model counts; boxes right = share of counted boxes that are a real near boll.", ""]
    G = {s: T.gts(V / s / "images") for s in ("test", "valid")}
    sets = [("TEST fair 12", "test", [k for k in G["test"] if not k.startswith("P01_2026-07-31")]),
            ("TEST all 16", "test", list(G["test"])), ("VALID 28", "valid", list(G["valid"]))]
    runs = [r.parent for r in sorted((V / "runs").glob("*/experiment.json"), key=lambda f: f.stat().st_mtime)
            if (r.parent / "weights" / "best.pt").exists()]
    preds = {}
    for d in runs:
        cfg = json.loads((d / "experiment.json").read_text())
        for s in ("test", "valid"):
            preds[d.name, s] = T.predict(d, V / s / "images", cfg["imgsz"], cfg["single"], cfg.get("tile", False), cfg.get("grid", 0))
    for title, s, keys in sets:
        L += [f"== {title}", f"{'model':<16}{'found':>7}{'open':>16}{'closed':>18}{'boxes right':>20}"]
        for d in runs:
            if json.loads((d / "experiment.json").read_text())["single"]:
                continue
            L.append(f"{d.name:<16}" + score(preds[d.name, s], G[s], keys))
        L.append("")
    txt = "\n".join(L); print(txt)
    (V / "scores_near_bolls.txt").write_text(txt, encoding="utf-8")
    print(V / "scores_near_bolls.txt")


if __name__ == "__main__":
    main()
