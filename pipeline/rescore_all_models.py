"""
Re-score every boll detector on the hand-labelled TEST pictures, and pick the best confidence threshold.

  python rescore_all_models.py

1. mAP table for all models: ALL 16 test pictures and FAIR 12 (no model trained on P01 31 Jul).
2. Confidence sweep on the VALID pictures (YOLO11n): precision / recall / F1 at each threshold ->
   best threshold (highest F1, open + closed together) -> applied to the FAIR test pictures, next to 0.5.
Ignore zones (hidden bolls) count for every class (rescore_boll_detector.match, fixed 12 Dec 2026).
Output: agrieye_output/boll_detector/data_native/scores_rescored.txt
"""
import numpy as np

import train_visit as T
import rescore_boll_detector as R

V = T.HOME / "data_native"
MODELS = [("tile80 (active)", "tile80_active", dict(tile=True)),
          ("YOLO26n", "y26", dict(grid=3)),
          ("YOLO11n", "y11", dict(grid=3)),
          ("YOLO26n-P2", "y26p2", dict(grid=3)),
          ("YOLO11n light A", "y11_lightA", dict(grid=3))]


def pred(run, folder, o):
    return T.predict(V / "runs" / run, folder, 800, False, o.get("tile", False), o.get("grid", 0))


def prf(p, g, conf, one_class=False):
    p = {k: [x for x in v if x[1] >= conf] for k, v in p.items()}
    if one_class:
        p = {k: [(0,) + tuple(x[1:]) for x in v] for k, v in p.items()}
        g = {k: [(0,) + tuple(x[1:]) for x in v] for k, v in g.items()}
    out = []
    for c in ([0] if one_class else [0, 1]):
        rows, n = R.match(p, g, c, 0.5, 0)
        tp = sum(h for _, h in rows); fp = len(rows) - tp
        out.append((tp, fp, n))
    tp, fp, n = map(sum, zip(*out))
    P = tp / (tp + fp) if tp + fp else 0.0; Rc = tp / n if n else 0.0
    return P, Rc, (2 * P * Rc / (P + Rc) if P + Rc else 0.0), out


def main():
    test = V / "test" / "images"; valid = V / "valid" / "images"
    tg = T.gts(test)
    fair = [k for k in tg if not k.startswith("P01_2026-07-31")]
    L = ["RE-SCORED (ignore zones now count for open AND closed)", ""]
    preds = {}
    for title, keys in ((f"ALL test pictures ({len(tg)})", list(tg)), (f"FAIR: pictures no model saw ({len(fair)})", fair)):
        L += [title, T.HEAD]
        for name, run, o in MODELS:
            if run not in preds:
                preds[run] = pred(run, test, o)
            p = preds[run]
            L.append(T.row(name, {k: p.get(k, []) for k in keys}, {k: tg[k] for k in keys}, False))
        L.append("")
    print("\n".join(L), flush=True)

    # confidence sweep on VALID (YOLO11n)
    vg = T.gts(valid)
    vp = pred("y11", valid, dict(grid=3))
    L += ["CONFIDENCE SWEEP - YOLO11n on VALID pictures (open + closed together, IoU 0.5)",
          f"{'conf':>6}{'P':>8}{'R':>8}{'F1':>8}   open found/wrong/hand   closed found/wrong/hand"]
    best = (0, 0.5)
    for conf in np.round(np.arange(0.05, 0.75, 0.05), 2):
        P, Rc, F, per = prf(vp, vg, conf)
        L.append(f"{conf:>6.2f}{100 * P:>7.1f}%{100 * Rc:>7.1f}%{100 * F:>7.1f}%   "
                 f"{per[0][0]:>5}/{per[0][1]:<4}/{per[0][2]:<5}          {per[1][0]:>5}/{per[1][1]:<4}/{per[1][2]}")
        if F > best[0]:
            best = (F, float(conf))
    bc = best[1]
    L += [f"-> best threshold on VALID: {bc:.2f} (F1 {100 * best[0]:.1f}%)", "",
          f"FAIR TEST pictures ({len(fair)}) - YOLO11n at 0.5 vs the threshold picked on VALID ({bc:.2f})"]
    tp_ = {k: preds["y11"].get(k, []) for k in fair}; tg_ = {k: tg[k] for k in fair}
    for conf in (0.5, bc):
        P, Rc, F, per = prf(tp_, tg_, conf)
        P1, R1, F1, _ = prf(tp_, tg_, conf, True)
        L.append(f"  conf {conf:.2f}:  2 classes P {100 * P:.1f}%  R {100 * Rc:.1f}%  F1 {100 * F:.1f}%"
                 f"  (open {per[0][0]}/{per[0][1]}/{per[0][2]}, closed {per[1][0]}/{per[1][1]}/{per[1][2]})"
                 f"  |  any boll P {100 * P1:.1f}%  R {100 * R1:.1f}%  F1 {100 * F1:.1f}%")
    txt = "\n".join(L)
    print("\n".join(L[L.index("CONFIDENCE SWEEP - YOLO11n on VALID pictures (open + closed together, IoU 0.5)"):]))
    (V / "scores_rescored.txt").write_text(txt + "\n\nfound/wrong/hand = right boxes / wrong boxes / hand-labelled bolls\n",
                                           encoding="utf-8")


if __name__ == "__main__":
    main()
