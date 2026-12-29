"""
SAM 3 text prompts on the re-check crops (17 Dec 2026, user asked to use SAM 3 for these categories).

For each crop (disease_autolabel/recheck/crops/<id>.png, leaf on black) SAM 3 is asked for every prompt below.
Per prompt we keep the best mask's score and how much of the leaf (non-black pixels) it covers.
No training; the crops and labels are not changed.

  C:\\AgriEYE\\.venv\\Scripts\\python.exe C:\\AgriEYE\\sam3_crop_sort.py [--limit 60]
-> C:\\AgriEYE\\disease_autolabel\\recheck\\sam3_scores.json   {id: {prompt: [score, coverage]}}
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image

D = Path(r"C:\AgriEYE\disease_autolabel\recheck")
MODEL = Path(r"C:\Users\Bharath\Downloads\sam3.pt")
PROMPTS = {
    "glare": ["glare", "overexposed white leaf"],
    "colour_cast": ["purple leaf", "brown leaf"],
    "dry_crumpled": ["dry leaf", "crumpled leaf"],
    "yellow": ["yellow leaf"],
    "stem": ["plant stem", "leaf stalk"],
    "green_leaf": ["green leaf"],                 # reference: a normal leaf
}
SIZE = 644                                         # SAM 3 input, multiple of 14


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--limit", type=int, default=0); a = ap.parse_args()
    from ultralytics.models.sam import SAM3SemanticPredictor
    pred = SAM3SemanticPredictor(overrides=dict(conf=0.2, task="segment", mode="predict", model=str(MODEL),
                                                device="cuda", imgsz=SIZE, save=False, verbose=False, half=True))
    flat = [(cat, p) for cat, ps in PROMPTS.items() for p in ps]
    items = json.load(open(D / "items.json"))
    if a.limit:
        items = items[:a.limit]
    out_p = D / ("sam3_scores_test.json" if a.limit else "sam3_scores.json")
    res_all, t0 = {}, time.time()
    for n, it in enumerate(items):
        im = Image.open(D / "crops" / f"{it['id']}.png").convert("RGB")
        s = SIZE / max(im.size)
        im = im.resize((max(1, round(im.width * s)), max(1, round(im.height * s))), Image.BICUBIC)
        canvas = Image.new("RGB", (SIZE, SIZE)); canvas.paste(im, (0, 0))
        arr = np.asarray(canvas); leaf = arr.max(axis=2) > 12; nleaf = max(1, int(leaf.sum()))
        pred.set_image(np.ascontiguousarray(arr[:, :, ::-1]))
        r = pred(text=[p for _, p in flat]); r = r[0] if isinstance(r, (list, tuple)) else r
        best = {}
        if r.masks is not None and len(r.masks):
            masks = r.masks.data.cpu().numpy() > 0.5
            for m, sc, c in zip(masks, r.boxes.conf.cpu().numpy(), r.boxes.cls.cpu().numpy().astype(int)):
                if m.shape != leaf.shape:
                    m = np.asarray(Image.fromarray(m.astype(np.uint8) * 255).resize(leaf.shape[::-1])) > 127
                cov = float((m & leaf).sum() / nleaf)
                cat = flat[c][0]
                if cat not in best or sc * cov > best[cat][0] * best[cat][1]:
                    best[cat] = [round(float(sc), 3), round(cov, 3)]
        res_all[it["id"]] = best
        if (n + 1) % 200 == 0:
            print(f"{n + 1}/{len(items)}  {time.time() - t0:.0f}s", flush=True)
            out_p.write_text(json.dumps(res_all), encoding="utf-8")
    out_p.write_text(json.dumps(res_all), encoding="utf-8")
    print(f"done {len(items)} crops in {time.time() - t0:.0f}s -> {out_p}")


if __name__ == "__main__":
    main()
