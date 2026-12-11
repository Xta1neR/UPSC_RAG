"""Diagnostic: python check_pyq.py  - shows whether PYQ PDFs were split into sensible question chunks."""
import json
import sqlite3
import config

conn = sqlite3.connect(str(config.CORPUS_DB))
rows = conn.execute("SELECT source_file, doc_type, text, meta FROM chunks WHERE doc_type IN ('prelims_pyq','mains_pyq') ORDER BY source_file, chunk_index").fetchall()
files = {}
for sf, dt, text, meta in rows:
    m = json.loads(meta)
    files.setdefault(sf, []).append((m.get("q_no", 0), len(text), m.get("atomic", False)))
print(f"{'file':<40}{'chunks':>7}{'max_q':>7}{'missing':>9}{'longest':>9}{'avg':>6}  atomic")
for sf, items in files.items():
    nums = [q for q, _, _ in items if q]
    lens = [l for _, l, _ in items]
    mx = max(nums) if nums else 0
    missing = len(set(range(1, mx + 1)) - set(nums)) if mx else 0
    flag = "  <-- merged chunks?" if max(lens) > 3000 else ""
    print(f"{sf[:39]:<40}{len(items):>7}{mx:>7}{missing:>9}{max(lens):>9}{sum(lens)//len(lens):>6}  {items[0][2]}{flag}")
print("\nNote: files that cover several years restart numbering, so 'missing' can be non-zero legitimately.")
