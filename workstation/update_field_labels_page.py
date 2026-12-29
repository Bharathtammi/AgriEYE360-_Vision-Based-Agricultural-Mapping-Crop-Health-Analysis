"""
Regenerate C:\\AgriEYE\\disease_autolabel\\field_labels\\index.html from the template in build_field_label_set.py,
keeping the current leaf order (pages 1-3 random, rest re-ordered) and the crops. Saved browser answers are kept
(same storage key; yellow_nospots / dead become "other").

  C:\\AgriEYE\\.venv\\Scripts\\python.exe C:\\AgriEYE\\update_field_labels_page.py

Examples in the header: leaves both page-1 passes agreed on (answers\\answers_page1*.csv).
"""
import csv
import json
import re
import sys
from pathlib import Path

from PIL import Image

sys.path.insert(0, r"C:\AgriEYE")
from build_field_label_set import HTML

D = Path(r"C:\AgriEYE\disease_autolabel\field_labels")
NOT_LEAF = [(2, "weed"), (16, "bract by a boll"), (28, "washed out vs sky"), (30, "thin sliver")]


def tile(uid, text):
    return (f'<span style="display:inline-block;margin:3px;text-align:center;font-size:11px">'
            f'<img src="crops/{uid}.png" style="width:80px;height:80px;object-fit:contain;background:#000">'
            f'<img src="context/{uid}.jpg" style="width:80px;height:80px;object-fit:contain"><br>{text}</span>')


def main():
    html = (D / "index.html").read_text(encoding="utf-8")
    items = re.search(r"const ITEMS=(\[.*?\]), PER=", html).group(1)
    a = {int(r["uid"]): r["answer"] for r in csv.DictReader(open(D / "answers" / "answers_page1.csv"))}
    b = {int(r["uid"]): r["answer"] for r in csv.DictReader(open(D / "answers" / "answers_page1_pass2.csv"))}
    leaf = [u for u in sorted(a) if a[u] == b.get(u) == "healthy"
            and min(Image.open(D / "crops" / f"{u}.png").size) >= 100][:4]
    ex = ('<div style="background:#333;padding:4px;margin-top:4px">Not a leaf: '
          + "".join(tile(u, t) for u, t in NOT_LEAF)
          + '<br>Leaf (healthy): ' + "".join(tile(u, "leaf") for u in leaf) + "</div>")
    n = len(json.loads(items))
    out = HTML.replace("__ITEMS__", items).replace("__N__", str(n)).replace("__EXAMPLES__", ex)
    (D / "index.html").write_text(out, encoding="utf-8")
    print("page rebuilt:", n, "leaves; leaf examples", leaf)


if __name__ == "__main__":
    main()
