"""
LIGHTING FILTERS for training tiles that contain an OPEN boll (more open-boll examples, no new photos).
Each copy gets a random mix of RGB / lighting changes that happen in the field:
  bright sun / dark evening (gamma + gain), warm evening light / cool morning-shade (white balance),
  overcast (less saturation + contrast), harsh midday (more contrast), passing shadow (dark band), haze.
Boxes do not move (only colours change), so the labels are copied unchanged. Used by train_visit.py --light-open N;
only TRAIN tiles are changed - valid / test pictures stay real.

  python light_aug.py preview      # sheet with one tile in every filter -> sample_results/light_aug_preview.jpg
"""
import random

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

FILTERS = ["bright_sun", "dark_evening", "warm_evening", "cool_morning", "overcast", "harsh_midday", "shadow", "haze"]


def apply(im, name, rng):
    a = np.asarray(im, np.float32) / 255.0
    if name == "bright_sun":
        a = a ** rng.uniform(0.65, 0.85) * rng.uniform(1.05, 1.2)
    elif name == "dark_evening":
        a = a ** rng.uniform(1.2, 1.5) * rng.uniform(0.6, 0.8)
    elif name == "warm_evening":                        # low sun: more red, less blue
        a = a * np.array([rng.uniform(1.08, 1.2), rng.uniform(0.98, 1.04), rng.uniform(0.75, 0.88)])
    elif name == "cool_morning":                        # shade / early light: bluish
        a = a * np.array([rng.uniform(0.85, 0.94), rng.uniform(0.97, 1.02), rng.uniform(1.06, 1.15)])
    elif name == "overcast":                            # flat light: less colour and contrast
        g = a.mean(2, keepdims=True); s = rng.uniform(0.55, 0.8); c = rng.uniform(0.75, 0.9)
        a = g + (a - g) * s
        a = a.mean() + (a - a.mean()) * c
    elif name == "harsh_midday":
        a = a.mean() + (a - a.mean()) * rng.uniform(1.15, 1.35)
    elif name == "shadow":                              # a soft dark band across part of the tile
        W, H = im.size; m = Image.new("L", (W, H), 0); d = ImageDraw.Draw(m)
        x0 = rng.uniform(-0.3, 0.7) * W; w = rng.uniform(0.25, 0.6) * W; sk = rng.uniform(-0.5, 0.5) * W
        d.polygon([(x0, 0), (x0 + w, 0), (x0 + w + sk, H), (x0 + sk, H)], fill=255)
        m = np.asarray(m.filter(ImageFilter.GaussianBlur(W / 25)), np.float32)[..., None] / 255.0
        a = a * (1 - m * rng.uniform(0.35, 0.55))
    elif name == "haze":
        h = rng.uniform(0.12, 0.25); a = a * (1 - h) + h * np.array([0.85, 0.88, 0.92])
    return Image.fromarray((np.clip(a, 0, 1) * 255 + 0.5).astype(np.uint8))


def relight(im, rng):
    """Random field lighting: one main filter, sometimes a second one on top. Returns (image, 'name+name')."""
    names = [rng.choice(FILTERS)]
    if rng.random() < 0.4:
        names.append(rng.choice([f for f in FILTERS if f != names[0]]))
    for n in names:
        im = apply(im, n, rng)
    return im, "+".join(names)


def preview():
    from pathlib import Path
    root = Path(__file__).resolve().parent
    tiles = root / "agrieye_output" / "boll_detector" / "data_native" / "variants" / "grid3" / "train"
    pick = None
    for lab in sorted((tiles / "labels").glob("*.txt")):
        if sum(l.startswith("0 ") for l in lab.read_text().splitlines()) >= 3:
            pick = tiles / "images" / f"{lab.stem}.jpg"; break
    im = Image.open(pick).convert("RGB").resize((400, 400))
    rng = random.Random(0)
    cells = [("original", im)] + [(n, apply(im, n, rng)) for n in FILTERS]
    sheet = Image.new("RGB", (3 * 410, 3 * 430), "white"); d = ImageDraw.Draw(sheet)
    for k, (n, t) in enumerate(cells):
        x, y = (k % 3) * 410 + 5, (k // 3) * 430 + 5
        sheet.paste(t, (x, y + 25)); d.text((x + 4, y + 5), n, fill="black")
    out = root / "sample_results" / "light_aug_preview.jpg"; sheet.save(out, quality=90)
    print(f"{pick.name}\n-> {out}")


if __name__ == "__main__":
    preview()
