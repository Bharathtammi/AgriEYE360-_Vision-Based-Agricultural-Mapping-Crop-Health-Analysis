"""
CLIP ZERO-SHOT test (OpenAI CLIP, no training): can a general vision-language model tell
  1. healthy vs diseased cotton leaves   - the 835 hand-labelled test leaves (disease_autolabel/dataset_cls/val)
  2. open vs closed cotton bolls          - the 2,970 hand-sorted boll crops (agrieye_output/boll_crops/{open,closed,not_boll})
Same test pictures as the SAM 3 tests, so the numbers compare directly.
Each class = several text prompts (averaged). Score = P(diseased) / P(open) from CLIP's softmax.

  python clip_zero_shot.py                 # ViT-B/16 and ViT-L/14
  python clip_zero_shot.py --models ViT-B/16
Output: sample_results/clip_zero_shot/report.txt, scores_<model>.csv
"""
import argparse
import csv
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
LEAVES = ROOT / "disease_autolabel" / "dataset_cls" / "val"
BOLLS = ROOT / "agrieye_output" / "boll_crops"
OUT = ROOT / "sample_results" / "clip_zero_shot"

PROMPTS = {
    "healthy": ["a photo of a healthy green cotton leaf", "a healthy cotton plant leaf with no spots",
                "a clean undamaged leaf", "a close-up of a healthy leaf"],
    "diseased": ["a photo of a diseased cotton leaf", "a cotton leaf with brown spots",
                 "a leaf with disease lesions and holes", "a close-up of a sick leaf with leaf spot disease"],
    "closed": ["a photo of a closed green or red cotton boll", "an unopened cotton boll",
               "a closed cotton fruit pod", "a young cotton boll that has not opened"],
    "open": ["a photo of an open cotton boll with white fluffy cotton", "a cotton boll bursting with white fibre",
             "white cotton lint in an opened boll", "a ripe open cotton boll"],
}


def auc(y, s):
    y = np.asarray(y, bool); s = np.asarray(s, float)
    r = s.argsort().argsort() + 1.0
    for v in np.unique(s):                                 # average ranks of ties
        m = s == v; r[m] = r[m].mean()
    P, N = y.sum(), (~y).sum()
    return (r[y].sum() - P * (P + 1) / 2) / (P * N)


def stats(y, s, thr):
    y = np.asarray(y, bool); p = np.asarray(s) >= thr
    tp, fp, fn = (p & y).sum(), (p & ~y).sum(), (~p & y).sum()
    return 100 * (p == y).mean(), 100 * tp / max(tp + fn, 1), 100 * tp / max(tp + fp, 1)


def best_acc(y, s):
    return max(stats(y, s, t) for t in np.unique(s))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["ViT-B/16", "ViT-L/14"])
    a = ap.parse_args()
    import clip
    import torch
    torch.set_num_threads(8)
    OUT.mkdir(parents=True, exist_ok=True)
    leaves = [(p, c == "diseased") for c in ("diseased", "healthy") for p in sorted((LEAVES / c).glob("*.png"))]
    bolls = [(p, c) for c in ("open", "closed", "not_boll") for p in sorted((BOLLS / c).glob("*.jpg"))]
    L = ["CLIP ZERO-SHOT (no training) - same test pictures as the SAM 3 tests", ""]
    for name in a.models:
        model, prep = clip.load(name, device="cpu"); model.eval()

        def text(keys):
            with torch.no_grad():
                t = []
                for k in keys:
                    e = model.encode_text(clip.tokenize(PROMPTS[k])); e = e / e.norm(dim=-1, keepdim=True)
                    m = e.mean(0); t.append(m / m.norm())
                return torch.stack(t)

        def score(paths, keys):
            T = text(keys); out = []
            for i in range(0, len(paths), 32):
                with torch.no_grad():
                    x = torch.stack([prep(Image.open(p).convert("RGB")) for p in paths[i:i + 32]])
                    f = model.encode_image(x); f = f / f.norm(dim=-1, keepdim=True)
                    out += (100 * f @ T.T).softmax(-1)[:, 1].tolist()
                print(f"  {name}: {i + len(paths[i:i + 32])}/{len(paths)}", flush=True)
            return np.array(out)

        ls = score([p for p, _ in leaves], ["healthy", "diseased"]); ly = [d for _, d in leaves]
        bs = score([p for p, _ in bolls], ["closed", "open"])
        with open(OUT / f"scores_{name.replace('/', '-')}.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh); w.writerow(["kind", "file", "truth", "clip_score"])
            w.writerows([("leaf", p.name, "diseased" if d else "healthy", f"{s:.4f}") for (p, d), s in zip(leaves, ls)])
            w.writerows([("boll", p.name, c, f"{s:.4f}") for (p, c), s in zip(bolls, bs)])
        acc, rec, pre = stats(ly, ls, 0.5); bacc = best_acc(ly, ls)
        L += [f"=== CLIP {name} ===",
              f"LEAVES ({len(ly)}: {sum(ly)} diseased, {len(ly) - sum(ly)} healthy)",
              f"  AUC {auc(ly, ls):.3f}   accuracy {acc:.1f} %   diseased recall {rec:.1f} %   diseased precision {pre:.1f} %   (CLIP's own choice)",
              f"  best-threshold accuracy {bacc[0]:.1f} % (recall {bacc[1]:.1f} %, precision {bacc[2]:.1f} %) - flatters CLIP"]
        m = np.array([c != "not_boll" for _, c in bolls]); by = [c == "open" for (_, c), k in zip(bolls, m) if k]; bs2 = bs[m]
        acc, rec, pre = stats(by, bs2, 0.5); bacc = best_acc(by, bs2)
        nb = bs[~m]
        L += [f"BOLLS ({len(by)} open/closed: {sum(by)} open, {len(by) - sum(by)} closed; + {len(nb)} not a boll)",
              f"  AUC {auc(by, bs2):.3f}   accuracy {acc:.1f} %   open recall {rec:.1f} %   open precision {pre:.1f} %   (CLIP's own choice)",
              f"  best-threshold accuracy {bacc[0]:.1f} % (open recall {bacc[1]:.1f} %, precision {bacc[2]:.1f} %) - flatters CLIP",
              f"  'not a boll' crops called open: {100 * (nb >= 0.5).mean():.0f} %", ""]
    L += ["REFERENCES (same test pictures)",
          "  leaves: SAM 3 best AUC 0.69 / acc 73.2 %;  always 'healthy' 65.4 %;  trained classifier v2 AUC 0.944 / acc 89.2 %",
          "  bolls : SAM 3 + colour rule acc 88.3 %, open recall 75.5 %, open precision 53.0 %;  always 'closed' 84.8 %;",
          "          trained ViT (Roboflow, 355 test crops) acc 97.7 %, open recall 91.7 %, open precision 95.7 %",
          "", "Prompts: " + "; ".join(f"{k}: {v}" for k, v in PROMPTS.items())]
    (OUT / "report.txt").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L) + f"\n\nSaved: {OUT}")


if __name__ == "__main__":
    main()
