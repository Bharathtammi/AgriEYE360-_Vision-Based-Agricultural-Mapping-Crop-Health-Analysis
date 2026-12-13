"""
How well does Qwen2.5-VL-3B (zero-shot, no training, no SAM) do on the hand-labelled boll TEST pictures?

Two jobs Qwen can be asked to do (it has no mask output, so no true segmentation):
  detect : picture cut into 3x3 overlapping pieces (same grid as the YOLO models, 40% of the view each);
           Qwen gives a box + "open"/"closed" for every boll in each piece; boxes put back on the picture.
  count  : one question per whole picture: how many open and closed bolls?

  python qwen_eval.py detect [--n 1] [--only NAME]   # resumable: every Qwen answer is saved in answers.jsonl
  python qwen_eval.py count  [--n 1] [--only NAME]
  python qwen_eval.py score                          # report.txt + sample pictures (*_qwen_vs_hand.jpg)

Scoring (same hand labels, ignore zones and 1440 frame as the YOLO scores):
  Qwen gives no confidence, so mAP is not possible -> Precision / Recall / F1 at IoU 0.5 (and 0.3 = rough box OK),
  next to YOLO11n (y11 run) at confidence 0.5 on the SAME pictures. "fair" = the 12 pictures no model trained on.
Output: sample_results/qwen_eval/
"""
import argparse
import json
import re
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

import qwen_segment as Q
import train_visit as T
import eval_roboflow_detect as E

ROOT = Path(__file__).resolve().parent
V = T.HOME / "data_native"
IMGS = V / "test" / "images"
OUT = ROOT / "sample_results" / "qwen_eval"
ANS = OUT / "answers.jsonl"
FRAME = 1440                              # hand labels are scored in a 1440 x 1440 frame
DETECT = ('Locate every cotton boll in the image, including small and partly hidden ones. '
          'Label each one "open" if white cotton fibre is visible, otherwise "closed". '
          'Output the bbox coordinates in JSON format: [{"bbox_2d": [x1, y1, x2, y2], "label": "open"}, ...]. '
          'If there is none, output [].')
COUNT = ('How many cotton bolls are in this image? Count open bolls (white cotton fibre visible) and closed bolls '
         '(green, red or brown pods) separately. Answer only in JSON: {"open": N, "closed": M}')


def pieces(W, H):
    t = 0.4
    xs = [0, 0.3, 0.6]
    return [(round(x * W), round(y * H), round((x + t) * W), round((y + t) * H)) for y in xs for x in xs]


def ask(model, proc, img, prompt, max_new=1500):
    import torch
    msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
    chat = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    inp = proc(text=[chat], images=[img], return_tensors="pt")
    _, gh, gw = inp["image_grid_thw"][0].tolist()
    with torch.no_grad():
        ids = model.generate(**inp, max_new_tokens=max_new, do_sample=False, repetition_penalty=1.05)
    text = proc.batch_decode(ids[:, inp["input_ids"].shape[1]:], skip_special_tokens=True)[0]
    return text, gw * 14, gh * 14


def parse_dets(text):
    """[(label, [x1,y1,x2,y2])] from Qwen's JSON (also when cut off)."""
    out = []
    for m in re.finditer(r'\{[^{}]*?"bbox_2d"\s*:\s*\[([^\]]*)\][^{}]*?\}', text):
        v = re.findall(r"[-\d.]+", m.group(1))
        lab = re.search(r'"label"\s*:\s*"([^"]*)"', m.group(0))
        if len(v) == 4:
            out.append(((lab.group(1).lower() if lab else "closed"), [float(x) for x in v]))
    return out


def load_answers():
    done = {}
    if ANS.exists():
        for l in ANS.read_text(encoding="utf-8").splitlines():
            if l.strip():
                r = json.loads(l); done[(r["job"], r["image"], r.get("piece", -1))] = r
    return done


def run(job, files):
    done = load_answers()
    model, proc = Q.load_qwen(1024)
    OUT.mkdir(parents=True, exist_ok=True)
    for f in files:
        img = Image.open(f).convert("RGB"); W, H = img.size
        jobs = list(enumerate(pieces(W, H))) if job == "detect" else [(-1, (0, 0, W, H))]
        t0 = time.time()
        for k, (x0, y0, x1, y1) in jobs:
            if (job, f.stem, k) in done:
                continue
            text, sw, sh = ask(model, proc, img.crop((x0, y0, x1, y1)), DETECT if job == "detect" else COUNT)
            r = dict(job=job, image=f.stem, piece=k, crop=[x0, y0, x1, y1], seen=[sw, sh], answer=text)
            with open(ANS, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(r) + "\n")
        print(f"{job} {f.name}: {time.time() - t0:.0f} s", flush=True)


def qwen_boxes(done):
    """Qwen detections per picture in the 1440 frame: {stem: [(cls, 1.0, box)]}."""
    per = defaultdict(list)
    for (job, stem, k), r in done.items():
        if job != "detect":
            continue
        x0, y0, x1, y1 = r["crop"]; sw, sh = r["seen"]
        W = Image.open(IMGS / f"{stem}.jpg").size[0]
        s = FRAME / W
        for lab, (a, b, c, d) in parse_dets(r["answer"]):
            fx, fy = (x1 - x0) / sw, (y1 - y0) / sh
            box = ((x0 + a * fx) * s, (y0 + b * fy) * s, (x0 + c * fx) * s, (y0 + d * fy) * s)
            if box[2] - box[0] < 3 or box[3] - box[1] < 3:
                continue
            if (box[2] - box[0]) * (box[3] - box[1]) > 0.5 * ((x1 - x0) * s) * ((y1 - y0) * s):
                continue                                  # one box over (most of) the piece = not a boll
            per[stem].append((0 if lab.startswith("open") else 1, 1.0, box))
    return {k: E.nms(v, 0.5) for k, v in per.items()}


def prf(preds, gts, iou, one_class=False):
    """Precision / recall / F1 at one overlap; ignore zones and bolls < 0 px handled as in the YOLO scoring."""
    import rescore_boll_detector as R
    if one_class:
        preds = {k: E.nms([(0, s, b) for _, s, b in v], 0.5) for k, v in preds.items()}
        gts = {k: [(0,) + tuple(x[1:]) for x in v] for k, v in gts.items()}
    res = {}
    for c in ([0] if one_class else [0, 1]):
        rows, n = R.match(preds, gts, c, iou, 0)
        tp = sum(h for _, h in rows); fp = len(rows) - tp
        P = tp / (tp + fp) if tp + fp else 0.0; Rc = tp / n if n else 0.0
        res[c] = (P, Rc, 2 * P * Rc / (P + Rc) if P + Rc else 0.0, tp, fp, n)
    return res


def score():
    done = load_answers()
    gts = T.gts(IMGS)
    qd = qwen_boxes(done)
    det_imgs = sorted({s for (j, s, _) in done if j == "detect"
                       and all(("detect", s, k) in done for k in range(9))})
    y11 = T.predict(V / "runs" / "y11", IMGS, 800, False, False, 3)
    y11 = {k: [p for p in v if p[1] >= E.SHOW_CONF] for k, v in y11.items()}
    L = ["QWEN2.5-VL-3B ZERO-SHOT on the hand-labelled TEST pictures (no training, no SAM)", ""]
    for title, keys in (("ALL", det_imgs), ("FAIR (no model trained on these)",
                                             [k for k in det_imgs if not k.startswith("P01_2026-07-31")])):
        if not keys:
            continue
        g = {k: gts[k] for k in keys}
        L += [f"DETECT - {title}: {len(keys)} pictures, 3x3 pieces each. P / R / F1 (found / wrong / hand bolls)"]
        for iou in (0.5, 0.3):
            for name, p in (("Qwen", qd), ("YOLO11n", y11)):
                p = {k: p.get(k, []) for k in keys}
                two = prf(p, g, iou); one = prf(p, g, iou, True)[0]
                cell = lambda r: f"{100 * r[0]:5.1f} {100 * r[1]:5.1f} {100 * r[2]:5.1f} ({r[3]}/{r[4]}/{r[5]})"
                L.append(f"  IoU {iou}  {name:<8} open {cell(two[0])} | closed {cell(two[1])} | any boll {cell(one)}")
        L.append("")
    cnt = {s: r for (j, s, _), r in done.items() if j == "count"}
    if cnt:
        L += ["COUNT - whole picture, one question. hand = labelled bolls (hidden/ignore not counted)",
              f"  {'picture':<36}{'hand open':>10}{'Qwen open':>10}{'hand closed':>12}{'Qwen closed':>12}"]
        eo, ec = [], []
        for s in sorted(cnt):
            m = re.search(r'"open"\s*:\s*(\d+).*?"closed"\s*:\s*(\d+)', cnt[s]["answer"], re.S)
            ho = sum(1 for x in gts[s] if x[0] == 0 and not (len(x) > 2 and x[2]))
            hc = sum(1 for x in gts[s] if x[0] == 1 and not (len(x) > 2 and x[2]))
            qo, qc = (int(m.group(1)), int(m.group(2))) if m else (None, None)
            if m:
                eo.append(abs(qo - ho)); ec.append(abs(qc - hc))
            L.append(f"  {s:<36}{ho:>10}{str(qo):>10}{hc:>12}{str(qc):>12}")
        if eo:
            L.append(f"  mean error per picture: open {np.mean(eo):.1f}, closed {np.mean(ec):.1f} bolls "
                     f"({len(eo)} of {len(cnt)} answers readable)")
    txt = "\n".join(L)
    print(txt)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "report.txt").write_text(txt + "\n", encoding="utf-8")
    for s in det_imgs:
        draw(s, gts[s], qd.get(s, []))


def draw(stem, g, q):
    img = Image.open(IMGS / f"{stem}.jpg").convert("RGB"); W, H = img.size; s = W / FRAME
    d = ImageDraw.Draw(img, "RGBA"); w = max(2, W // 500)
    for x in g:
        b = [v * s for v in x[1]]
        d.rectangle(b, outline=(150, 150, 150) if len(x) > 2 and x[2] else (255, 255, 255), width=w)
    for c, _, box in q:
        b = [v * s for v in box]
        d.rectangle([b[0] - w, b[1] - w, b[2] + w, b[3] + w], outline=(0, 255, 255) if c == 0 else (255, 40, 200), width=w * 2)
    f = ImageFont.truetype("arial.ttf", max(18, W // 60))
    d.rectangle([0, 0, W, W // 22], fill=(0, 0, 0, 170))
    d.text((10, 5), "Qwen: CYAN = open, MAGENTA = closed  |  hand: WHITE box (grey = hidden/ignore)", fill=(255, 255, 255), font=f)
    img.save(OUT / f"{stem}_qwen_vs_hand.jpg", quality=85)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("job", choices=["detect", "count", "score"])
    ap.add_argument("--n", type=int, default=0)
    ap.add_argument("--only", help="one picture name (stem)")
    a = ap.parse_args()
    if a.job == "score":
        return score()
    files = sorted(IMGS.glob("*.jpg"))
    if a.only:
        files = [f for f in files if f.stem == a.only]
    if a.n:
        files = files[:a.n]
    run(a.job, files)


if __name__ == "__main__":
    main()
