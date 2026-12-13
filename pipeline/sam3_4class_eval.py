"""
SAM 3 ALONE, 4 classes, on the 4-direction views: segment AND check how well it does.

  python sam3_4class_eval.py run          # segment the hand-labelled check views (resumable)
  python sam3_4class_eval.py score        # compare with your hand labels -> report.txt
  python sam3_4class_eval.py all          # both
  python sam3_4class_eval.py run --views all   # segment every view in agrieye_output/pov_all (no scoring)

One SAM 3 call per view with 4 text prompts:
  0 open_boll    "open cotton boll"
  1 closed_boll  "closed cotton boll"
  2 healthy_leaf "healthy leaf"
  3 diseased_leaf "diseased leaf"
Duplicates are removed inside each group (bolls / leaves) only, so a boll on a leaf is never deleted by the leaf.
Each object keeps the class of its best-scoring prompt.

Check views (hand labels, never SAM 3's own guesses):
  bolls : roboflow_export/1_cotton_boll_detection/test   18 views, hand-checked boxes (open / closed)
  leaves: agrieye_output/pov_dataset/leaves.jsonl, split=valid   32 views, your sorted outlines
          (healthy / diseased; "rejected" and leaves mostly outside the view are ignored, not counted as errors)

Output: sample_results/sam3_4class_eval/
  sam3_dets.jsonl          every SAM 3 object (view, class, score, box, polygon)
  labels/<view>.txt        YOLO segmentation labels, 4 classes (polygons)
  overlays/<view>.jpg      SAM 3 masks drawn (green healthy, red diseased, white open, orange closed)
  report.txt, per_view.csv, errors_<task>.jpg
"""
import argparse
import csv
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "sample_results" / "sam3_4class_eval"
BOLL_TEST = ROOT / "roboflow_export" / "1_cotton_boll_detection" / "test"
POV = ROOT / "agrieye_output" / "pov_dataset"
POV_ALL = ROOT / "agrieye_output" / "pov_all"
CLS_MODEL = ROOT / "disease_autolabel" / "models" / "disease_cls" / "weights" / "best.pt"
CLS_TRAIN = ROOT / "disease_autolabel" / "dataset_cls" / "train"
SIZE = 1440
NAMES = ["open_boll", "closed_boll", "healthy_leaf", "diseased_leaf"]
PROMPTS = ["open cotton boll", "closed cotton boll", "healthy leaf", "diseased leaf"]
GROUP = {0: "boll", 1: "boll", 2: "leaf", 3: "leaf"}
COL = {0: (255, 255, 255), 1: (255, 150, 0), 2: (40, 220, 60), 3: (230, 40, 40)}
IOU = 0.5
ACTIVE_PROMPTS = PROMPTS          # --bolls-only: just the two boll prompts (class ids stay 0 open, 1 closed)


# ------------------------------------------------------------------ views
def check_views():
    """[(name, image_path)] for the hand-labelled boll test views + leaf valid views."""
    views = [(p.stem, p) for p in sorted((BOLL_TEST / "images").glob("*.jpg"))]
    seen = set()
    for l in load_leaf_gt_raw():
        key = (l["date"], l["photo_id"], l["dir"])
        if key in seen:
            continue
        seen.add(key)
        views.append((leaf_view_name(l), POV / "views" / l["date"] / f"{l['photo_id']}_{l['dir']}.jpg"))
    return views


def leaf_view_name(l):
    return f"{l['plant']}_{l['date']}_{l['photo_id']}_{l['dir']}"


def load_leaf_gt_raw():
    return [d for d in (json.loads(x) for x in open(POV / "leaves.jsonl", encoding="utf-8") if x.strip())
            if d["split"] == "valid"]


# ------------------------------------------------------------------ run
def box_iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    if inter <= 0:
        return 0.0
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def nms_by_group(dets, thr=0.6):
    dets = sorted(dets, key=lambda d: -d["score"])
    kept = []
    for d in dets:
        if all(GROUP[k["cls"]] != GROUP[d["cls"]] or box_iou(d["box"], k["box"]) < thr for k in kept):
            kept.append(d)
    return kept


def segment(predictor, path):
    img = Image.open(path).convert("RGB")
    predictor.set_image(np.ascontiguousarray(np.asarray(img)[:, :, ::-1]))
    res = predictor(text=ACTIVE_PROMPTS)
    res = res[0] if isinstance(res, (list, tuple)) else res
    dets = []
    if res.masks is not None and len(res.masks):
        for box, score, cls, poly in zip(res.boxes.xyxy.cpu().numpy(), res.boxes.conf.cpu().numpy(),
                                         res.boxes.cls.cpu().numpy().astype(int), res.masks.xy):
            if len(poly) >= 3:
                dets.append(dict(cls=int(cls), score=round(float(score), 4),
                                 box=[round(float(v), 1) for v in box],
                                 polygon=[[round(float(x), 1), round(float(y), 1)] for x, y in poly]))
    return img, nms_by_group(dets)


def draw(img, dets, path, small=False):
    im = img.copy()
    dr = ImageDraw.Draw(im, "RGBA")
    for d in sorted(dets, key=lambda d: GROUP[d["cls"]] == "boll"):      # bolls on top of leaves
        c = COL[d["cls"]]
        dr.polygon([tuple(p) for p in d["polygon"]], fill=c + (70,), outline=c + (255,), width=2)
    dr.rectangle([0, 0, SIZE, 40], fill=(0, 0, 0, 190))
    n = Counter(d["cls"] for d in dets)
    dr.text((10, 12), "SAM 3 alone   " + "   ".join(f"{NAMES[k]} {n[k]}" for k in range(4)) +
            "   (white open, orange closed, green healthy, red diseased)", fill=(255, 255, 255))
    if small:
        im = im.resize((SIZE // 2, SIZE // 2))
    im.save(path, quality=85)


def copy_map():
    """Exact-copy views in pov_all -> the view of the original photo (from the pipeline's sam3.jsonl)."""
    f = ROOT / "agrieye_output" / "pov_all_labels" / "sam3.jsonl"
    rows = [json.loads(x) for x in open(f, encoding="utf-8") if x.strip()]
    by_name = {(Path(r["view"]).name): Path(r["view"]) for r in rows}
    out = {}
    for r in rows:
        if r["copy_of"]:
            orig = by_name.get(f"{Path(r['copy_of']).stem}_{r['direction']}.jpg")
            if orig is not None:
                out[Path(r["view"])] = orig
    return out


def write_view(out, name, img, dets, small):
    (out / "labels" / f"{name}.txt").write_text("".join(
        f"{d['cls']} " + " ".join(f"{x / SIZE:.5f} {y / SIZE:.5f}" for x, y in d["polygon"]) + "\n"
        for d in dets), encoding="utf-8")
    draw(img, dets, out / "overlays" / f"{name}.jpg", small)


def cmd_run(args):
    sys.path.insert(0, str(ROOT))
    from sam3_autolabel import build_predictor
    vname = lambda p: f"{p.parent.name}_{p.stem}"
    copies = {}
    if args.views == "all":
        out = OUT / ("all_views_bolls" if args.bolls_only else "all_views")
        copies = copy_map()
        views = [(vname(p), p) for p in sorted(POV_ALL.rglob("*.jpg")) if p not in copies]
    else:
        out = OUT
        views = list(dict(check_views()).items())          # a view in both check sets is segmented once
    dets_file = out / "sam3_dets.jsonl"
    for d in ("labels", "overlays"):
        (out / d).mkdir(parents=True, exist_ok=True)
    done = {json.loads(x)["view"] for x in open(dets_file, encoding="utf-8")} if dets_file.exists() else set()
    todo = [v for v in views if v[0] not in done][:args.limit or None]
    print(f"{len(views)} views to segment ({len(copies)} exact copies skipped), {len(done)} already done, "
          f"{len(todo)} left")
    if todo:
        predictor, _ = build_predictor(ROOT / "sam3.pt", args.conf, args.device)
        t0 = time.time()
        with open(dets_file, "a", encoding="utf-8") as fh:
            for k, (name, path) in enumerate(todo, 1):
                img, dets = segment(predictor, path)
                fh.write(json.dumps(dict(view=name, path=str(path), dets=dets)) + "\n")
                fh.flush()
                write_view(out, name, img, dets, args.views == "all")
                s = (time.time() - t0) / k
                n = Counter(NAMES[d["cls"]] for d in dets)
                print(f"  {k}/{len(todo)} {name}: {dict(n)}  {s:.0f} s/view, ~{s * (len(todo) - k) / 3600:.1f} h left",
                      flush=True)
    if copies and not args.limit:
        got = {json.loads(x)["view"]: json.loads(x)["dets"] for x in open(dets_file, encoding="utf-8")}
        n = 0
        for cp, orig in copies.items():
            if vname(orig) in got:
                write_view(out, vname(cp), Image.open(cp).convert("RGB"), got[vname(orig)], True)
                n += 1
        print(f"{n} exact-copy views given their original's masks")
    if args.views == "all" and not args.limit:
        summary_all(out)
    names = NAMES[:len(ACTIVE_PROMPTS)]
    (out / "data.yaml").write_text(f"train: images\nval: images\nnc: {len(names)}\nnames: " + str(names) + "\n",
                                   encoding="utf-8")


def summary_all(out):
    rows = [json.loads(x) for x in open(out / "sam3_dets.jsonl", encoding="utf-8")]
    by_date = defaultdict(Counter)
    for r in rows:
        date = Path(r["path"]).parent.name
        by_date[date]["views"] += 1
        by_date[date].update(NAMES[d["cls"]] for d in r["dets"])
    names = NAMES[:len(ACTIVE_PROMPTS)]
    leaves = len(names) == 4
    last = (lambda c: f"{pct(c['diseased_leaf'], c['diseased_leaf'] + c['healthy_leaf']):>12}") if leaves else \
           (lambda c: f"{pct(c['open_boll'], c['open_boll'] + c['closed_boll']):>10}")
    L = [f"SAM 3 ALONE, {len(names)} classes {names}, every unique 4-direction view (exact copies not counted)", "",
         f"{'date':<12}{'views':>6}" + "".join(f"{n:>15}" for n in names) + (f"{'% diseased':>12}" if leaves else f"{'% open':>10}")]
    tot = Counter()
    for date in sorted(by_date):
        c = by_date[date]; tot.update(c)
        L.append(f"{date:<12}{c['views']:>6}" + "".join(f"{c[n]:>15}" for n in names) + last(c))
    L.append(f"{'TOTAL':<12}{tot['views']:>6}" + "".join(f"{tot[n]:>15}" for n in names) + last(tot))
    L += ["", "These are SAM 3's own class guesses. On the hand-labelled check views (report.txt one folder up)",
          "it found 87% of bolls, but only 38% of open bolls were found AND called open (most were called closed).",
          "So open counts here are too low; use the masks as outlines and judge open/closed with the R1 classifier."]
    if leaves:
        L.append("'diseased leaf' was only 22% precise (it picks red leaves).")
    (out / "summary.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


# ------------------------------------------------------------------ score
def poly_mask(poly, box):
    x0, y0, x1, y1 = box
    m = np.zeros((y1 - y0, x1 - x0), np.uint8)
    cv2.fillPoly(m, [np.round(np.asarray(poly) - [x0, y0]).astype(np.int32)], 1)
    return m


def mask_iou(pa, ba, pb, bb):
    if box_iou(ba, bb) <= 0:
        return 0.0
    u = [int(min(ba[0], bb[0])), int(min(ba[1], bb[1])), int(max(ba[2], bb[2])) + 1, int(max(ba[3], bb[3])) + 1]
    a, b = poly_mask(pa, u), poly_mask(pb, u)
    inter = np.logical_and(a, b).sum()
    return float(inter) / max(1, np.logical_or(a, b).sum())


def pbox(poly):
    p = np.asarray(poly)
    return [float(p[:, 0].min()), float(p[:, 1].min()), float(p[:, 0].max()), float(p[:, 1].max())]


def ap50(scores_tp, n_gt):
    """VOC all-point AP from [(score, is_tp)]."""
    if n_gt == 0:
        return float("nan")
    s = sorted(scores_tp, key=lambda x: -x[0])
    tp = np.cumsum([t for _, t in s]); fp = np.cumsum([1 - t for _, t in s])
    rec = tp / n_gt; prec = tp / np.maximum(tp + fp, 1e-9)
    mrec = np.concatenate([[0], rec, [1]]); mpre = np.concatenate([[0], prec, [0]])
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def greedy_match(preds, gts, iou_fn, ignore=()):
    """preds sorted by score. Returns list of (pred, gt or None, ignored)."""
    used = set()
    out = []
    for p in preds:
        best, bi = IOU, None
        for i, g in enumerate(gts):
            if i in used:
                continue
            v = iou_fn(p, g)
            if v >= best:
                best, bi = v, i
        if bi is not None:
            used.add(bi); out.append((p, gts[bi], False)); continue
        ig = any(iou_fn(p, g) >= IOU for g in ignore)
        out.append((p, None, ig))
    return out, used


def pct(a, b):
    return f"{100 * a / b:.1f}%" if b else "n/a"


def cmd_score(args):
    dets = {d["view"]: d for d in (json.loads(x) for x in open(OUT / "sam3_dets.jsonl", encoding="utf-8"))}
    L = []
    per_view = []

    # ---------------- bolls
    boll_views = [p.stem for p in sorted((BOLL_TEST / "images").glob("*.jpg"))]
    gt_n = Counter()
    agn, per_cls = [], defaultdict(list)
    conf_m = Counter()
    for v in boll_views:
        gts = []
        for line in (BOLL_TEST / "labels" / f"{v}.txt").read_text().split("\n"):
            if line.strip():
                c, x, y, w, h = line.split()[:5]
                x, y, w, h = (float(t) * SIZE for t in (x, y, w, h))
                gts.append(dict(cls=int(c), box=[x - w / 2, y - h / 2, x + w / 2, y + h / 2]))
        gt_n.update(g["cls"] for g in gts)
        preds = sorted([d for d in dets[v]["dets"] if GROUP[d["cls"]] == "boll"], key=lambda d: -d["score"])
        bi = lambda p, g: box_iou(p["box"], g["box"])
        m, used = greedy_match(preds, gts, bi)                       # class-agnostic: does SAM 3 find the boll?
        agn += [(p["score"], int(g is not None)) for p, g, _ in m]
        for p, g, _ in m:
            if g is not None:
                conf_m[(g["cls"], p["cls"])] += 1
        for c in (0, 1):                                            # class-aware AP
            mc, _ = greedy_match([p for p in preds if p["cls"] == c], [g for g in gts if g["cls"] == c], bi)
            per_cls[c] += [(p["score"], int(g is not None)) for p, g, _ in mc]
        per_view.append(dict(view=v, task="bolls", gt=len(gts), sam3=len(preds), found=len(used)))
    n_gt = gt_n[0] + gt_n[1]
    tp = sum(t for _, t in agn)
    L += ["SAM 3 ALONE, 4 text prompts in one call, on hand-labelled 4-direction views (1440 px, conf "
          f"{args.conf_note})",
          f"Prompts: {dict(zip(NAMES, PROMPTS))}", "",
          "1) COTTON BOLLS: 18 test views, hand-checked boxes (open %d, closed %d). Match = box IoU >= 0.5" % (gt_n[0], gt_n[1]),
          "",
          f"  Finding bolls (open/closed ignored):  precision {pct(tp, len(agn))}  recall {pct(tp, n_gt)}  "
          f"AP50 {100 * ap50(agn, n_gt):.1f}%   ({tp} of {n_gt} found, {len(agn) - tp} extra boxes)",
          "  Per class (box must also have the right class):"]
    for c in (0, 1):
        t = sum(x for _, x in per_cls[c])
        L.append(f"    {NAMES[c]:<12} AP50 {100 * ap50(per_cls[c], gt_n[c]):5.1f}%   precision {pct(t, len(per_cls[c]))}"
                 f"   recall {pct(t, gt_n[c])}   ({len(per_cls[c])} SAM 3 boxes, {gt_n[c]} true)")
    L += ["  Open vs closed on the bolls SAM 3 did find (rows = truth, columns = SAM 3):",
          f"    {'':<14}{'SAM3 open':>10}{'SAM3 closed':>12}"]
    for g in (0, 1):
        L.append(f"    {'true ' + NAMES[g].split('_')[0]:<14}{conf_m[(g, 0)]:>10}{conf_m[(g, 1)]:>12}")
    ok = conf_m[(0, 0)] + conf_m[(1, 1)]
    L.append(f"    open/closed correct: {pct(ok, sum(conf_m.values()))}   "
             f"(the trained boll classifier R1 scores 97.7% on boll crops)")

    # ---------------- leaves
    raw = load_leaf_gt_raw()
    by_view = defaultdict(list)
    for l in raw:
        by_view[leaf_view_name(l)].append(l)
    lgt_n = Counter()
    lagn = []
    lconf = Counter()
    matched_pairs = []
    unl = 0
    for v, ls in sorted(by_view.items()):
        gts, ign = [], []
        for l in ls:
            g = dict(cls={"healthy": 2, "diseased": 3}.get(l["label"]), polygon=l["polygon"], box=pbox(l["polygon"]),
                     crop=l["crop"])
            (gts if g["cls"] is not None and l["inside"] >= 0.6 else ign).append(g)
        lgt_n.update(g["cls"] for g in gts)
        preds = sorted([dict(d, box=pbox(d["polygon"])) for d in dets[v]["dets"] if GROUP[d["cls"]] == "leaf"],
                       key=lambda d: -d["score"])
        mi = lambda p, g: mask_iou(p["polygon"], p["box"], g["polygon"], g["box"])
        m, used = greedy_match(preds, gts, mi, ign)
        lagn += [(p["score"], int(g is not None)) for p, g, ig in m if not ig]
        unl += sum(1 for p, g, ig in m if g is None and not ig)
        for p, g, _ in m:
            if g is not None:
                lconf[(g["cls"], p["cls"])] += 1
                matched_pairs.append((v, p, g))
        per_view.append(dict(view=v, task="leaves", gt=len(gts), sam3=len(preds), found=len(used)))
    ln = lgt_n[2] + lgt_n[3]
    ltp = sum(t for _, t in lagn)
    L += ["", "2) LEAVES: 32 valid views, your sorted outlines (healthy %d, diseased %d). Match = mask IoU >= 0.5" % (lgt_n[2], lgt_n[3]),
          "   (SAM 3 masks that land on a leaf you rejected, or on a leaf mostly outside the view, are ignored)", "",
          f"  Finding leaves (health ignored):  recall {pct(ltp, ln)}  ({ltp} of {ln} labelled leaves found)",
          f"  SAM 3 leaf masks not on any labelled leaf: {unl}. NOT counted as wrong: your labels only cover leaves",
          "  that SAM 3 outlined on the panoramas earlier, so many real leaves have no label (precision was checked",
          "  by hand on 9 Nov instead: 426/426 outlines were real leaves).",
          "  Healthy vs diseased on the leaves SAM 3 found (rows = your label, columns = SAM 3 prompt that won):",
          f"    {'':<16}{'SAM3 healthy':>13}{'SAM3 diseased':>15}"]
    for g in (2, 3):
        L.append(f"    {'true ' + NAMES[g].split('_')[0]:<16}{lconf[(g, 2)]:>13}{lconf[(g, 3)]:>15}")
    lok = lconf[(2, 2)] + lconf[(3, 3)]
    dtp, dfp, dfn = lconf[(3, 3)], lconf[(2, 3)], lconf[(3, 2)]
    L.append(f"    accuracy {pct(lok, sum(lconf.values()))}   diseased precision {pct(dtp, dtp + dfp)}   "
             f"diseased recall {pct(dtp, dtp + dfn)}   (always saying 'healthy' would give "
             f"{pct(lconf[(2, 2)] + lconf[(2, 3)], sum(lconf.values()))})")

    # ---------------- same leaves, judged by the trained disease classifier v2
    if CLS_MODEL.exists() and matched_pairs and not args.no_v2:
        from ultralytics import YOLO
        sys.path.insert(0, str(ROOT))
        import pipeline as P
        trained_on = {f.stem for f in CLS_TRAIN.rglob("*.png")}
        pairs = [x for x in matched_pairs if Path(x[2]["crop"]).stem not in trained_on]
        crops, cur, img = [], None, None
        for v, p, g in pairs:
            path = Path(dets[v]["path"])
            if path != cur:
                cur, img = path, Image.open(path).convert("RGB")
            b = [int(max(0, p["box"][0])), int(max(0, p["box"][1])), int(min(SIZE, p["box"][2] + 1)), int(min(SIZE, p["box"][3] + 1))]
            crops.append(P.masked_crop(img, [tuple(q) for q in p["polygon"]], b))
        model = YOLO(str(CLS_MODEL))
        d_idx = [k for k, n in model.names.items() if n == "diseased"][0]
        pd = []
        for i in range(0, len(crops), 64):
            pd += [float(r.probs.data[d_idx]) for r in model.predict(crops[i:i + 64], imgsz=224, verbose=False)]
        c2 = Counter()
        c3 = Counter()
        for (v, p, g), q in zip(pairs, pd):
            c2[(g["cls"], 3 if q >= 0.5 else 2)] += 1
            c3[(g["cls"], p["cls"])] += 1
        a2 = c2[(2, 2)] + c2[(3, 3)]; a3 = c3[(2, 2)] + c3[(3, 3)]
        L += ["", f"  Same SAM 3 leaf masks, judged by the trained disease classifier v2 instead "
                  f"({len(pairs)} leaves; {len(matched_pairs) - len(pairs)} leaves v2 was trained on are left out):",
              f"    {'':<20}{'accuracy':>9}{'dis. precision':>16}{'dis. recall':>13}"]
        for nm, c in (("SAM 3 prompt", c3), ("v2 classifier", c2)):
            L.append(f"    {nm:<20}{pct(c[(2, 2)] + c[(3, 3)], sum(c.values())):>9}"
                     f"{pct(c[(3, 3)], c[(3, 3)] + c[(2, 3)]):>16}{pct(c[(3, 3)], c[(3, 3)] + c[(3, 2)]):>13}")

    L += ["", "Caveats:",
          "- The leaf labels started as SAM 3 outlines on the panoramas, so leaf recall here is optimistic.",
          "  The boll boxes were hand-checked and missed bolls were added by hand, so boll recall is fairer.",
          "- Small sets: 18 boll views (50 open bolls), 32 leaf views (185 diseased leaves).",
          "- Only one prompt wording per class was tried; other wordings may score differently."]
    rep = "\n".join(L)
    (OUT / "report.txt").write_text(rep + "\n", encoding="utf-8")
    with open(OUT / "per_view.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(per_view[0])); w.writeheader(); w.writerows(per_view)
    print(rep)
    print(f"\nFiles: {OUT}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "score", "all"])
    ap.add_argument("--views", default="check", choices=["check", "all"])
    ap.add_argument("--conf", type=float, default=0.3)
    ap.add_argument("--device", default=None)
    ap.add_argument("--no-v2", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--bolls-only", action="store_true", help="segment only open / closed cotton bolls")
    args = ap.parse_args()
    if args.bolls_only:
        global ACTIVE_PROMPTS
        ACTIVE_PROMPTS = PROMPTS[:2]
    args.conf_note = args.conf
    if args.cmd in ("run", "all"):
        cmd_run(args)
    if args.cmd in ("score", "all") and args.views != "all":
        cmd_score(args)


if __name__ == "__main__":
    main()
