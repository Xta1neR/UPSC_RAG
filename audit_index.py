"""
audit_index.py - verify the index is clean BEFORE you deploy it.

    python audit_index.py          # prints a report, writes data/index_audit.md, exit code 1 on FAIL

Checks: expected file inventory, OCR completeness, empty pages, chunk density, chapter detection,
PYQ parsing (4 options / answers / explanations / numbering gaps / merged questions), and PYQ->chapter links.
"""
from __future__ import annotations

import json
import math
import sys
from collections import Counter, defaultdict

import config
from retriever import ChunkDB

EXPECTED_NCERT = {   # (family, class) -> number of PDFs
    ("Geography", 9): 1, ("Geography", 10): 1, ("Geography", 11): 2, ("Geography", 12): 2,
    ("History", 9): 1, ("History", 10): 1, ("History", 11): 1, ("History", 12): 3,
    ("Polity", 9): 1, ("Polity", 10): 1, ("Polity", 11): 2, ("Polity", 12): 2,
    ("Economy", 9): 1, ("Economy", 10): 1, ("Economy", 11): 1, ("Economy", 12): 1,
    ("Science & Technology", 9): 1, ("Science & Technology", 10): 1, ("Science & Technology", 12): 1,
    ("Sociology", 11): 1, ("Sociology", 12): 2,
    ("Art & Culture", 11): 2, ("Art & Culture", 12): 1,
}
EXPECTED_PRELIMS = {"Ancient History", "Art & Culture", "Current Affairs", "Environment & Ecology", "Geography",
                    "Economy", "Polity", "Medieval History", "Modern History", "Science & Technology"}


class Report:
    def __init__(self):
        self.lines, self.fails, self.warns = [], 0, 0

    def add(self, level: str, msg: str):
        tag = {"FAIL": "❌ FAIL", "WARN": "⚠  WARN", "OK": "✅ ok  ", "INFO": "·"}[level]
        self.lines.append(f"{tag}  {msg}")
        self.fails += level == "FAIL"
        self.warns += level == "WARN"

    def head(self, t: str):
        self.lines.append(f"\n## {t}")


def audit() -> Report:
    R = Report()
    db = ChunkDB()
    manifest = json.loads(config.MANIFEST.read_text()) if config.MANIFEST.exists() else {}
    files = [v["stats"] for v in manifest.values() if "stats" in v]
    if not files:
        R.add("FAIL", "No ingest statistics found - run `python ingest.py --reindex` first.")
        return R

    # ------------------------------------------------------------------ inventory
    R.head("1. Inventory")
    nc = [f for f in files if f["doc_type"] == "ncert"]
    have = Counter((f["family"], f["class_level"]) for f in nc)
    for key, want in sorted(EXPECTED_NCERT.items()):
        got = have.get(key, 0)
        if got != want:
            R.add("FAIL" if got < want else "WARN", f"NCERT {key[0]} class {key[1]}: expected {want} file(s), indexed {got}")
    extra = [k for k in have if k not in EXPECTED_NCERT]
    for k in extra:
        R.add("WARN", f"Unexpected NCERT group {k} ({have[k]} file(s)) - check class/subject detection")
    got_pre = {f["subject"] for f in files if f["doc_type"] == "prelims_pyq"}
    for s in sorted(EXPECTED_PRELIMS - got_pre):
        R.add("FAIL", f"Prelims PYQ file missing/misclassified for subject: {s}")
    got_mains = {f["gs_paper"] for f in files if f["doc_type"] == "mains_pyq"}
    for p in sorted({1, 2, 3, 4} - got_mains):
        R.add("FAIL", f"Mains GS paper {p} not indexed")
    if R.fails == 0:
        R.add("OK", f"{len(nc)} NCERT + {len(got_pre)} Prelims PYQ + {len(got_mains)} Mains files, as expected")

    # ------------------------------------------------------------------ NCERT quality
    R.head("2. NCERT books (OCR, text density, chapters)")
    for f in sorted(nc, key=lambda x: (x["family"], x["class_level"], x["file"])):
        name, pg = f["file"], max(f["pages"], 1)
        bad = []
        if f.get("ocr_missing", 0):
            bad.append(("FAIL", f"{f['ocr_missing']} page(s) need OCR but Tesseract was unavailable"))
        if f["empty_pages"] / pg > 0.10:
            bad.append(("FAIL", f"{f['empty_pages']}/{pg} pages are empty after extraction"))
        elif f["empty_pages"] / pg > 0.04:
            bad.append(("WARN", f"{f['empty_pages']}/{pg} pages are empty (blank/figure pages are normal up to ~4%)"))
        if f["chunks"] / pg < 0.6:
            bad.append(("FAIL", f"only {f['chunks']} chunks for {pg} pages - text extraction failed"))
        if f["chars"] / pg < 500:
            bad.append(("WARN", f"low text density ({f['chars'] // pg} chars/page)"))
        content = [c for c in f.get("chapters", []) if c["content"] and c["chunks"] > 0]
        if f.get("chapter_method") == "none" and pg > 60:
            bad.append(("WARN", f"no chapters detected in a {pg}-page book - add it to chapter_overrides.json"))
        elif len(content) == 0:
            bad.append(("FAIL", "no content chapters found"))
        for lvl, msg in bad:
            R.add(lvl, f"{name}: {msg}")
        if not bad:
            R.add("OK", f"{name}: {pg} pages, OCR on {f['ocr_used']}, {len(content)} chapters via {f.get('chapter_method')}, {f['chunks']} chunks")
        for c in f.get("chapters", []):
            if c["content"] and 0 < c["chunks"] < 2 and c["p2"] - c["p1"] > 6:
                R.add("WARN", f"{name}: chapter '{c['title'][:50]}' spans {c['p2'] - c['p1'] + 1} pages but has {c['chunks']} chunk(s)")

    # ------------------------------------------------------------------ PYQ quality
    R.head("3. PYQ files (question splitting, options, answers)")
    pq_total = {"prelims_pyq": 0, "mains_pyq": 0}
    for f in sorted([x for x in files if x["doc_type"] != "ncert"], key=lambda x: (x["doc_type"], x["file"])):
        name, n = f["file"], f.get("items", 0)
        if f.get("fallback_paragraphs") or n == 0:
            R.add("FAIL", f"{name}: no questions detected (layout not recognised) - run inspect_pdf.py on it")
            continue
        pq_total[f["doc_type"]] += n
        bad = []
        if n < 15:
            bad.append(("WARN", f"only {n} questions detected"))
        if f["doc_type"] == "prelims_pyq":
            p4, ans = f["parsed_4opt"] / n, f["with_answer"] / n
            if p4 < 0.80:
                bad.append(("FAIL", f"only {p4:.0%} of questions have 4 parseable options"))
            elif p4 < 0.95:
                bad.append(("WARN", f"{p4:.0%} of questions have 4 parseable options"))
            if ans < 0.50:
                bad.append(("FAIL", f"only {ans:.0%} have an answer key (inline or table)"))
            elif ans < 0.90:
                bad.append(("WARN", f"{ans:.0%} have an answer key"))
            if f.get("answer_conflicts", 0):
                bad.append(("WARN", f"{f['answer_conflicts']} answers disagree between inline text and key table"))
        max_len = 5000 if f.get("gs_paper") == 4 else 3500
        if f.get("longest", 0) > max_len:
            bad.append(("WARN", f"longest item is {f['longest']} chars - some questions may be merged"))
        if f.get("dup_qno", 0) > max(5, n * 0.1) and f.get("runs", 1) < 2:
            bad.append(("WARN", f"{f['dup_qno']} repeated question numbers"))
        for lvl, msg in bad:
            R.add(lvl, f"{name}: {msg}")
        if not bad:
            extra = f", answers {f['with_answer']}/{n}" if f["doc_type"] == "prelims_pyq" else ""
            R.add("OK", f"{name}: {n} questions{extra}")

    # ------------------------------------------------------------------ links
    R.head("4. PYQ -> NCERT chapter links")
    links = db.conn.execute("SELECT l.pyq_id, l.sim, l.confident, c.doc_type, c.subject_family FROM pyq_links l "
                            "JOIN chunks c ON c.id=l.pyq_id WHERE l.rank=1").fetchall()
    if not links:
        R.add("FAIL", "No PYQ links - run `python ingest.py --link-only`")
    else:
        by = defaultdict(lambda: [0, 0])
        for r in links:
            by[r["doc_type"]][0] += r["confident"]
            by[r["doc_type"]][1] += 1
        for dt, (c, t) in by.items():
            pct = c / t
            R.add("OK" if pct >= 0.70 else "WARN", f"{dt}: {c}/{t} confidently linked ({pct:.0%}); rest attach to nearest chapter")
        fam = defaultdict(lambda: [0, 0])
        for r in links:
            if r["doc_type"] == "prelims_pyq":
                fam[r["subject_family"]][0] += r["confident"]
                fam[r["subject_family"]][1] += 1
        for f_, (c, t) in sorted(fam.items()):
            if t >= 10 and c / t < 0.5:
                R.add("WARN", f"Prelims '{f_}': only {c / t:.0%} confident links - NCERT coverage of this PYQ set is thin (normal for Current Affairs)")
        ch_cnt = db.conn.execute("SELECT COUNT(DISTINCT source_file||'|'||chapter) FROM pyq_links WHERE rank=1").fetchone()[0]
        n_ch = len(db.list_chapters())
        R.add("INFO", f"{ch_cnt}/{n_ch} chapters are the best match for at least one PYQ")

    # ------------------------------------------------------------------ workload
    R.head("5. Workload check")
    study_days = 62
    ch = db.list_chapters()
    R.add("INFO", f"{len(ch)} NCERT chapters, {pq_total['prelims_pyq']} Prelims PYQs, {pq_total['mains_pyq']} Mains PYQs")
    per_day_ch = len(ch) / study_days
    per_day_mcq = math.ceil(pq_total["prelims_pyq"] / study_days)
    per_day_mains = pq_total["mains_pyq"] / study_days
    R.add("INFO", f"First pass in 62 study days => {per_day_ch:.1f} chapters/day, {per_day_mcq} Prelims PYQs/day, {per_day_mains:.1f} Mains Qs/day")
    if per_day_mcq > config.DAILY_MCQS:
        R.add("WARN", f"Daily MCQs are set to {config.DAILY_MCQS}; to cover every Prelims PYQ by Day 75 set UPSC_DAILY_MCQS={per_day_mcq} "
                      "(or rely on the '10 more questions' button and the DPP/exam days)")
    if per_day_ch > 6:
        R.add("WARN", f"{per_day_ch:.1f} chapters/day is heavy - consider dropping low-yield books from file_list.txt")
    return R


def main():
    R = audit()
    text = "\n".join(R.lines)
    verdict = "FAIL" if R.fails else ("PASS with warnings" if R.warns else "PASS")
    out = f"# Index audit - {verdict}\n{R.fails} failure(s), {R.warns} warning(s)\n{text}\n"
    (config.DATA_DIR / "index_audit.md").write_text(out, encoding="utf-8")
    print(out)
    print(f"(saved to {config.DATA_DIR / 'index_audit.md'})")
    sys.exit(1 if R.fails else 0)


if __name__ == "__main__":
    main()
