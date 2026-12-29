"""
Re-order the field labelling page (16 Dec 2026, user said yes).

Pages 1-3 (positions 0-899, random order) stay as they are: they become the unbiased test sample.
The rest are shown spottiest first (pixel spot measure from build_old_diseased_review.spot_score, no AI model),
so the rare diseased leaves come early. Leaf uids do not change, so saved answers stay valid.

  C:\\AgriEYE\\.venv\\Scripts\\python.exe C:\\AgriEYE\\reorder_field_labels.py

Writes order.json (uid list in page order, with spot scores) and rewrites the ITEMS list in index.html.
"""
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, r"C:\AgriEYE")
from build_old_diseased_review import spot_score

D = Path(r"C:\AgriEYE\disease_autolabel\field_labels")
KEEP = 900


def main():
    html = (D / "index.html").read_text(encoding="utf-8")
    m = re.search(r"const ITEMS=(\[.*?\]), PER=", html)
    uids = [x["uid"] for x in json.loads(m.group(1))]
    head, rest = uids[:KEEP], uids[KEEP:]
    score = {u: spot_score(D / "crops" / f"{u}.png") for u in rest}
    rest.sort(key=lambda u: -score[u])
    order = head + rest
    (D / "order.json").write_text(json.dumps({"random_test_part": head, "spot_sorted_part": rest,
                                              "spot": {str(u): round(s, 3) for u, s in score.items()}}), encoding="utf-8")
    html = html.replace(m.group(1), json.dumps([{"uid": u} for u in order]))
    (D / "index.html").write_text(html, encoding="utf-8")
    print(f"kept {len(head)} random (pages 1-3), sorted {len(rest)} spottiest first")


if __name__ == "__main__":
    main()
