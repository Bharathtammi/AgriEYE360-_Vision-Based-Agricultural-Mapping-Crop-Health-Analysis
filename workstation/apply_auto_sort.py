"""
Put Claude's colour/shape suggestions (auto_sort_rules.py -> recheck/suggested.json) onto the re-check page as
starting labels marked "auto" (17 Dec 2026). The user confirms or changes them; the download lists every crop
whose label differs from the original (auto + own changes).
  C:\\AgriEYE\\.venv\\Scripts\\python.exe C:\\AgriEYE\\apply_auto_sort.py
"""
import json, sys
sys.path.insert(0, r"C:\AgriEYE")
from build_recheck_page import HTML, OUT
items = json.load(open(OUT / "items.json")); sug = json.load(open(OUT / "suggested.json"))
page = []
for x in items:
    s = sug.get(str(x["id"]))
    auto = bool(s) and s != x["label"]
    page.append({"id": x["id"], "orig": x["label"], "label": s if auto else x["label"], "auto": auto, "where": x["where"]})
n = sum(p["auto"] for p in page)
(OUT / "index.html").write_text(HTML.replace("__ITEMS__", json.dumps(page)).replace("__N__", str(len(page)))
                                .replace("__NAUTO__", str(n)), encoding="utf-8")
print(n, "auto-sorted crops on", OUT / "index.html")
