"""
Re-order field labelling pages 4+ by v2ext's diseased score (17 Dec 2026, user said yes).
Pages 1-3 (positions 0-899, random) stay as they are: the unbiased test sample.
Pages 4+ : most likely diseased first (v2ext p(diseased)). Leaf uids do not change, so saved answers stay valid.
Backups: index_spot_order.html, order_spot.json (previous pixel-spot order).

  C:\\AgriEYE\\.venv\\Scripts\\python.exe C:\\AgriEYE\\reorder_field_labels_v2ext.py
"""
import json
import re
from pathlib import Path
from ultralytics import YOLO

D = Path(r"C:\AgriEYE\disease_autolabel\field_labels")
M = Path(r"C:\AgriEYE\disease_autolabel\models\disease_cls_v2ext\weights\best.pt")
KEEP = 900


def main():
    html = (D / "index.html").read_text(encoding="utf-8")
    m = re.search(r"const ITEMS=(\[.*?\]), PER=", html)
    uids = [x["uid"] for x in json.loads(m.group(1))]
    head, rest = uids[:KEEP], uids[KEEP:]
    model = YOLO(str(M)); d = [k for k, v in model.names.items() if v == "diseased"][0]
    score = {}
    for i in range(0, len(rest), 256):
        part = rest[i:i + 256]
        for u, r in zip(part, model.predict([str(D / "crops" / f"{u}.png") for u in part], imgsz=224, verbose=False)):
            score[u] = float(r.probs.data[d])
    rest.sort(key=lambda u: -score[u])
    (D / "order.json").write_text(json.dumps({"random_test_part": head, "v2ext_sorted_part": rest,
                                              "p_diseased": {str(u): round(s, 3) for u, s in score.items()}}), encoding="utf-8")
    html = html.replace(m.group(1), json.dumps([{"uid": u} for u in head + rest]))
    (D / "index.html").write_text(html, encoding="utf-8")
    s = sorted(score.values(), reverse=True)
    print(f"kept {len(head)} random (pages 1-3), sorted {len(rest)} by v2ext")
    for t in (0.5, 0.3, 0.2):
        print(f"  p >= {t}: {sum(x >= t for x in s)} leaves (= first {sum(x >= t for x in s) / 300:.1f} pages after page 3)")


if __name__ == "__main__":
    main()
