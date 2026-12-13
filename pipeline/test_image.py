"""
Test the boll detectors on ANY picture (e.g. downloaded from the internet). No training.

  python test_image.py "C:\\Users\\bhara\\Downloads\\cotton.jpg"          # one picture
  python test_image.py "C:\\Users\\bhara\\Downloads\\cotton_pics"          # every picture in a folder
  python test_image.py <picture or folder> --model y26                   # only one model (y26 or tile80)
  python test_image.py <picture or folder> --conf 0.4                    # stricter cut-off (default 0.25)

Models: tile80 = the ACTIVE boll detector (YOLO11n), y26 = the new YOLO26n (full-size views).
Each picture is run at two sizes (800 and 1280): small pictures / close-ups work better at 800, big or far views at 1280.
Output: sample_results/internet_test/<picture>_<model>_<size>.jpg   (pink = open boll, cyan = closed boll, with confidence)
        + summary.txt  (number of open / closed boxes per picture)
"""
import argparse
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent
H = ROOT / "agrieye_output" / "boll_detector"
MODELS = {"tile80": H / "boll_det" / "weights" / "best.pt",
          "y26": H / "data_native" / "runs" / "y26" / "weights" / "best.pt"}
OUT = ROOT / "sample_results" / "internet_test"
EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def font(n):
    try:
        return ImageFont.truetype("arial.ttf", n)
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--model", choices=list(MODELS) + ["both"], default="both")
    ap.add_argument("--conf", type=float, default=0.25)
    a = ap.parse_args()
    p = Path(a.path.strip('"'))
    pics = sorted(f for f in p.iterdir() if f.suffix.lower() in EXT) if p.is_dir() else [p]
    if not pics:
        raise SystemExit(f"No pictures found in {p}")
    from ultralytics import YOLO
    names = list(MODELS) if a.model == "both" else [a.model]
    models = {n: YOLO(str(MODELS[n])) for n in names}
    OUT.mkdir(parents=True, exist_ok=True)
    lines = [f"{'picture':<40}{'model':<8}{'size':>6}{'open':>6}{'closed':>8}"]
    for f in pics:
        im = Image.open(f).convert("RGB")
        lw = max(2, im.size[0] // 400); fs = max(12, im.size[0] // 60)
        for n, m in models.items():
            for sz in (800, 1280):
                r = m.predict(im, imgsz=sz, conf=a.conf, iou=0.5, max_det=1000, device="cpu", verbose=False)[0]
                out = im.copy(); d = ImageDraw.Draw(out); no = nc = 0
                for b, s, c in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist(), r.boxes.cls.tolist()):
                    col = (255, 79, 216) if c == 0 else (47, 208, 255)
                    no += c == 0; nc += c == 1
                    d.rectangle(b, outline=col, width=lw)
                    d.text((b[0] + 3, b[1] + 2), f"{'open' if c == 0 else 'closed'} {s:.2f}", fill=col, font=font(fs))
                d.rectangle((0, 0, out.size[0], fs + 12), fill=(0, 0, 0))
                d.text((6, 4), f"{n}  size {sz}  cut-off {a.conf}:  open {no}, closed {nc}", fill="white", font=font(fs))
                o = OUT / f"{f.stem}_{n}_{sz}.jpg"
                out.save(o, quality=92)
                lines.append(f"{f.name[:39]:<40}{n:<8}{sz:>6}{no:>6}{nc:>8}")
                print(f"  {f.name}  {n:<6} size {sz}: open {no}, closed {nc}  -> {o.name}", flush=True)
    with open(OUT / "summary.txt", "a", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n\n")
    print(f"\nPictures with boxes: {OUT}")


if __name__ == "__main__":
    main()
