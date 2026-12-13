"""
Qwen2.5-VL-3B ZERO-SHOT test (open vision-language model you can ask questions; no training).
Asks each picture one question and reads the model's answer probabilities:
  leaves: "Is this cotton leaf healthy or diseased?"   -> score = P(diseased)
  bolls : "Is this cotton boll open or closed?"        -> score = P(open)
Sample: N leaves + N bolls, half of each class (seed 0), from the SAME test pictures as the SAM 3 / CLIP tests;
CLIP ViT-L/14 is scored on the identical sample for a fair comparison. Resumable (answers saved per picture).

Needs (install once, in cmd):
  "C:\\Users\\bhara\\Downloads\\.venv\\Scripts\\python.exe" -m pip install "transformers>=4.49,<5" accelerate
First run downloads the model (~7.5 GB) to C:\\Users\\bhara\\.cache\\huggingface. Close browsers first (needs ~8 GB RAM).

  python qwen_vl_test.py              # 200 leaves + 200 bolls (~1-2 h on CPU)
  python qwen_vl_test.py --n 20       # quick try
  python qwen_vl_test.py report       # scores only
Output: sample_results/qwen_vl_test/answers.jsonl, report.txt
"""
import argparse
import csv
import json
import random
import time
from pathlib import Path

import numpy as np
from PIL import Image

import clip_zero_shot as C

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "sample_results" / "qwen_vl_test"
MODEL = "Qwen/Qwen2.5-VL-3B-Instruct"
Q = {"leaf": ("Is this cotton leaf healthy or diseased? Answer with one word: healthy or diseased.", "healthy", "diseased"),
     "boll": ("Is this cotton boll open (white cotton fibre visible) or closed? Answer with one word: open or closed.", "closed", "open")}


def sample(n):
    rnd = random.Random(0); h = n // 2
    dis = sorted((C.LEAVES / "diseased").glob("*.png")); hea = sorted((C.LEAVES / "healthy").glob("*.png"))
    op = sorted((C.BOLLS / "open").glob("*.jpg")); cl = sorted((C.BOLLS / "closed").glob("*.jpg"))
    return ([("leaf", p, True) for p in rnd.sample(dis, h)] + [("leaf", p, False) for p in rnd.sample(hea, h)] +
            [("boll", p, True) for p in rnd.sample(op, h)] + [("boll", p, False) for p in rnd.sample(cl, h)])


def run(items):
    import torch
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
    torch.set_num_threads(8)
    done = set()
    f = OUT / "answers.jsonl"
    if f.exists():
        done = {json.loads(l)["file"] for l in f.read_text(encoding="utf-8").splitlines() if l.strip()}
    todo = [it for it in items if it[1].name not in done]
    if not todo:
        return
    print(f"Loading {MODEL} (CPU, bfloat16) ...", flush=True)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(MODEL, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True).eval()
    proc = AutoProcessor.from_pretrained(MODEL, min_pixels=128 * 28 * 28, max_pixels=256 * 28 * 28)
    tok = proc.tokenizer
    first = lambda w: tok.encode(w, add_special_tokens=False)[0]
    t0 = time.time()
    with open(f, "a", encoding="utf-8") as fh:
        for k, (kind, p, truth) in enumerate(todo, 1):
            q, neg, pos = Q[kind]
            msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": q}]}]
            text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            x = proc(text=[text], images=[Image.open(p).convert("RGB")], return_tensors="pt")
            with torch.no_grad():
                logits = model(**x).logits[0, -1].float()
            ids = {w: [first(w), first(w.capitalize())] for w in (neg, pos)}
            lp = {w: torch.logsumexp(logits[v], 0).item() for w, v in ids.items()}
            score = float(np.exp(lp[pos]) / (np.exp(lp[pos]) + np.exp(lp[neg])))
            answer = tok.decode(int(logits.argmax())).strip()
            fh.write(json.dumps(dict(kind=kind, file=p.name, truth=truth, score=round(score, 4), answer=answer)) + "\n"); fh.flush()
            print(f"  {k}/{len(todo)} {kind} {p.name}: P({pos})={score:.2f} answer='{answer}' "
                  f"({(time.time() - t0) / k:.1f} s/picture)", flush=True)


def report():
    rows = [json.loads(l) for l in (OUT / "answers.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    clip = {}
    cf = ROOT / "sample_results" / "clip_zero_shot" / "scores_ViT-L-14.csv"
    if cf.exists():
        clip = {(r["kind"], r["file"]): float(r["clip_score"]) for r in csv.DictReader(open(cf, encoding="utf-8"))}
    L = ["Qwen2.5-VL-3B ZERO-SHOT (no training) vs CLIP ViT-L/14 on the SAME balanced sample", ""]
    for kind, name, pos in (("leaf", "LEAVES", "diseased"), ("boll", "BOLLS", "open")):
        rs = [r for r in rows if r["kind"] == kind]
        if not rs:
            continue
        y = [r["truth"] for r in rs]; s = np.array([r["score"] for r in rs])
        acc, rec, pre = C.stats(y, s, 0.5)
        L += [f"{name} ({len(rs)}: {sum(y)} {pos}, {len(y) - sum(y)} other; balanced, so guessing = 50 %)",
              f"  Qwen2.5-VL-3B   AUC {C.auc(y, s):.3f}   accuracy {acc:.1f} %   {pos} recall {rec:.1f} %   {pos} precision {pre:.1f} %"]
        cs = [clip.get((kind, r["file"])) for r in rs]
        if all(v is not None for v in cs):
            acc, rec, pre = C.stats(y, cs, 0.5)
            L.append(f"  CLIP ViT-L/14   AUC {C.auc(y, cs):.3f}   accuracy {acc:.1f} %   {pos} recall {rec:.1f} %   {pos} precision {pre:.1f} %")
        answers = {}
        for r in rs:
            answers[r["answer"]] = answers.get(r["answer"], 0) + 1
        L += [f"  Qwen's first word: {answers}", ""]
    L += ["Score = model's probability of the answer word (accuracy at 0.5 = its own answer).",
          "Trained models on the full test sets: disease classifier v2 AUC 0.944 / 89.2 %; boll ViT 97.7 %."]
    (OUT / "report.txt").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L) + f"\n\nSaved: {OUT / 'report.txt'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", nargs="?", default="run", choices=["run", "report"])
    ap.add_argument("--n", type=int, default=200)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.cmd == "run":
        run(sample(a.n))
    report()


if __name__ == "__main__":
    main()
