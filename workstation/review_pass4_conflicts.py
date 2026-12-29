from prepare_disease_pass4 import OUT
from pathlib import Path
from collections import defaultdict
from html import escape
import csv
groups = defaultdict(set)
with (OUT/'excluded.csv').open() as stream:
    for row in csv.DictReader(stream):
        groups[row['sha256']].add((row['split'],row['class'],Path(row['source'])))
page = ['<!doctype html><meta charset=utf-8><title>AgriEYE | Label review</title><style>body{background:#f6f5ef;color:#163c32;font:16px system-ui;margin:4%}main{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:18px}article{padding:18px;background:white;border-radius:12px}img{width:100%;height:240px;object-fit:contain;background:#172321}a{color:#146355}</style><h1>Cotton leaf label conflicts</h1><p>17 unique crops excluded from pass 4. Select a filename to inspect the source. The numbered crop filenames are page 1 UIDs.</p><main>']
for num, entries in enumerate(sorted(groups.values(),key=lambda e: not any(c=='diseased' for s,c,p in e)),1):
    s,c,p = sorted(entries)[0]
    page.append(f'<article><b>{num:02} &nbsp; {s.upper()}</b><p><img src="{p.as_uri()}"></p>')
    for s,c,p in sorted(entries):
        page.append(f'<div>{c} &nbsp; <a href="{p.as_uri()}">{escape(p.name)}</a></div>')
    page.append('</article>')
(OUT/'review.html').write_text(''.join(page)+'</main>',encoding='utf8')
