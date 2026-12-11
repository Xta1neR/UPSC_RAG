"""
inspect_pdf.py - see exactly what the pipeline sees in one PDF (for debugging a FAIL/WARN in the audit).

    python inspect_pdf.py "upsc-prelims-modern-history.pdf"             # summary + parsed samples
    python inspect_pdf.py "upsc-prelims-modern-history.pdf" --pages 1-2 # also dump raw text of pages 1-2
    python inspect_pdf.py "NCERT-Class-11-Geography-Part-1.pdf" --ocr   # OCR the first pages and compare

Paste this output to get layout-specific parser fixes.
"""
import argparse
import re
import sys
from pathlib import Path

import config
import ingest
from pyq_parse import extract_key_blocks, parse_question_text


def find(name: str) -> Path:
    for p in ingest.read_file_list()[0]:
        if name.lower() in p.name.lower() or name.lower() in str(p).lower():
            return p
    raise SystemExit(f"No file matching '{name}' in file_list.txt")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--pages", help="e.g. 1-3 : dump raw extracted text")
    ap.add_argument("--ocr", action="store_true", help="OCR the first 3 pages and show length vs native text")
    a = ap.parse_args()
    import pymupdf
    path = find(a.name)
    info = ingest.classify(path)
    doc = pymupdf.open(str(path))
    print(f"FILE {path}\nclassified as {info}\npages: {len(doc)}  | TOC entries: {len(doc.get_toc())}")
    need = []
    native = []
    for i, pg in enumerate(doc, 1):
        t = pg.get_text("text") or ""
        native.append(t)
        if ingest.needs_ocr(pg, t):
            need.append(i)
    print(f"pages needing OCR: {len(need)} {need[:25]}{' ...' if len(need) > 25 else ''}")
    print("chars per page (first 15):", [len(t.strip()) for t in native[:15]])
    ok, why = ingest.ocr_available()
    print("Tesseract:", "ready" if ok else f"NOT available ({why})")

    if a.pages:
        s, _, e = a.pages.partition("-")
        for p in range(int(s), int(e or s) + 1):
            print(f"\n----- raw text, page {p} -----\n{native[p - 1][:3000]}")
    if a.ocr and ok and need:
        sha = ingest.file_sha256(path)
        res, _ = ingest.run_ocr(path, sha, need[:3], 1, config.OCR_DPI)
        for p, t in res.items():
            print(f"\n----- OCR page {p} (native {len(native[p - 1].strip())} chars, OCR {len(t.strip())} chars) -----\n{t[:1500]}")

    pages = [(i, ingest.clean_text(t)) for i, t in enumerate(native, 1)]
    if info["doc_type"] == "ncert":
        spans, how = ingest.chapter_spans(doc, pages, path)
        print(f"\nChapter detection: {how}")
        for t, p1, p2 in spans:
            print(f"  {'*' if ingest.is_content_title(t) else ' '} pp.{p1}-{p2}  {t}")
        print("(* = treated as study content)")
    else:
        mains = info["doc_type"] == "mains_pyq"
        items, st = ingest.build_pyq_items(pages, mains)
        print(f"\nQuestion detection: {len(items)} items | {st}")
        nums = [it["q_no"] for it in items]
        print("question numbers (first 60):", nums[:60])
        if not mains:
            lines = [ln for _, t in pages for ln in t.split("\n")]
            blocks = extract_key_blocks(lines)
            print(f"answer-key tables found: {len(blocks)}", [len(b[0]) for b in blocks])
            ok4 = sum(1 for it in items if parse_question_text(it["text"]))
            okans = sum(1 for it in items if (parse_question_text(it['text']) or {}).get('answer') or it.get('_key'))
            print(f"parsed 4 options: {ok4}/{len(items)} | with answer: {okans}/{len(items)}")
        for it in items[:3] + items[-2:]:
            print(f"\n--- Q{it['q_no']} (p.{it['page_start']}) raw ---\n{it['text'][:700]}")
            if not mains:
                print("parsed:", parse_question_text(it["text"]))


if __name__ == "__main__":
    main()
