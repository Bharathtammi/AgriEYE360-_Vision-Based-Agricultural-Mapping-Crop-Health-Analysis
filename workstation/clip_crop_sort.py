"""
Auto-sort of the re-check crops with CLIP ViT-L/14 zero-shot (17 Dec 2026, user asked for auto-sort into:
dry / crumpled, green leaf, glare / overexposed white, plant stem / leaf stalk, purple / brown leaf).
SAM 3 could not tell these apart on single crops; CLIP compares each crop with text descriptions.
No training; labels are suggestions only.

  C:\\AgriEYE\\.venv\\Scripts\\python.exe C:\\AgriEYE\\clip_crop_sort.py
-> C:\\AgriEYE\\disease_autolabel\\recheck\\clip_scores.json  {id: {category: prob}}
"""
import json
from pathlib import Path

import clip
import torch
from PIL import Image

D = Path(r"C:\AgriEYE\disease_autolabel\recheck")
CATS = {
    "dry_crumpled": ["a photo of a dry brown crumpled dead leaf", "a withered dry curled leaf"],
    "green_leaf": ["a photo of a green leaf", "a close-up of a fresh green plant leaf"],
    "glare": ["an overexposed washed-out white leaf in bright sunlight", "a leaf with strong white glare"],
    "stem": ["a photo of a plant stem", "a thin leaf stalk", "a close-up of a green stem"],
    "colour_cast": ["a purple leaf", "a reddish brown tinted leaf", "a leaf with a purple colour"],
}


def main():
    dev = "cuda"
    model, prep = clip.load("ViT-L/14", device=dev); model.eval()
    names = list(CATS)
    with torch.no_grad():
        T = []
        for c in names:
            t = model.encode_text(clip.tokenize(CATS[c]).to(dev)).float()
            t = t / t.norm(dim=-1, keepdim=True); t = t.mean(0); T.append(t / t.norm())
        T = torch.stack(T)
        items = json.load(open(D / "items.json")); out = {}
        for i in range(0, len(items), 64):
            batch = items[i:i + 64]
            x = torch.stack([prep(Image.open(D / "crops" / f"{it['id']}.png").convert("RGB")) for it in batch]).to(dev)
            f = model.encode_image(x).float(); f = f / f.norm(dim=-1, keepdim=True)
            p = (100 * f @ T.T).softmax(-1).cpu().numpy()
            for it, row in zip(batch, p):
                out[it["id"]] = {c: round(float(v), 3) for c, v in zip(names, row)}
    (D / "clip_scores.json").write_text(json.dumps(out), encoding="utf-8")
    from collections import Counter
    print(len(out), "crops; top category:", Counter(max(v, key=v.get) for v in out.values()))


if __name__ == "__main__":
    main()
