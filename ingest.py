"""
ingest.py - build the search index from your PDFs (run on your laptop).

    python ingest.py                  # index new/changed files, then link PYQs to NCERT chapters
    python ingest.py --reindex        # rebuild everything (OCR results are cached, so this is cheap)
    python ingest.py --only Geography # only files whose path contains the text
    python ingest.py --link-only      # just recompute PYQ -> chapter links
    python ingest.py --stats

Quality features: OCR for scanned/garbled pages (cached, parallel), duplicate-file detection,
front-matter exclusion, TOC/regex/manual chapter detection, PYQ answer-key tables, PYQ->chapter links.
Then run:  python audit_index.py
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import config
from pyq_parse import extract_key_blocks, parse_question_text
from retriever import ChunkDB, embed_documents, get_collection


# =========================================================================== file list
def _build_basename_index() -> dict[str, Path]:
    idx: dict[str, Path] = {}
    if config.CORPUS_DIR.exists():
        for p in config.CORPUS_DIR.rglob("*.pdf"):
            idx.setdefault(p.name.lower(), p)
    return idx


def _resolve(entry: str, basename_idx: dict[str, Path]) -> list[Path]:
    cands = [Path(entry)]
    if not Path(entry).is_absolute():
        cands.append(config.CORPUS_DIR / entry)
    if os.name != "nt":
        unix = entry.replace("\\", "/")
        marker = "RAG MATERIALS/"
        if marker in unix:
            cands.append(config.CORPUS_DIR / unix.split(marker, 1)[1])
        cands.append(config.CORPUS_DIR / unix)
    for c in cands:
        try:
            if c.is_file() and c.suffix.lower() == ".pdf":
                return [c]
            if c.is_dir():
                return sorted(c.rglob("*.pdf"))
        except OSError:
            continue
    hit = basename_idx.get(Path(entry.replace("\\", "/")).name.lower())
    return [hit] if hit else []


def read_file_list(list_path: Path = config.FILE_LIST) -> tuple[list[Path], list[str]]:
    found, missing, seen = [], [], set()
    basename_idx = _build_basename_index()
    if Path(list_path).exists():
        for line in Path(list_path).read_text(encoding="utf-8-sig", errors="ignore").splitlines():
            s = line.strip().strip('"').strip("'")
            if not s or s.startswith("#"):
                continue
            paths = _resolve(s, basename_idx)
            if not paths and not s.lower().endswith(".pdf"):
                continue
            if not paths:
                missing.append(s)
            for p in paths:
                if str(p) not in seen:
                    seen.add(str(p))
                    found.append(p)
    else:
        print(f"[ingest] WARNING: {list_path} not found")
    if not found:
        print("[ingest] No usable entries in file_list.txt - scanning corpus folder instead.")
        found = sorted(basename_idx.values())
    return found, missing


# =========================================================================== classification
_ROMAN = {"ix": 9, "x": 10, "xi": 11, "xii": 12}


def classify(path: Path) -> dict:
    name = path.stem.lower()
    if "mains" in name:
        doc_type = "mains_pyq"
    elif "prelims" in name or "pyq" in name:
        doc_type = "prelims_pyq"
    else:
        doc_type = "ncert"
    try:
        rel = path.relative_to(config.CORPUS_DIR)
        folder_hint = rel.parts[0] if len(rel.parts) > 1 else ""
    except ValueError:
        folder_hint = path.parent.name
    folder_hint = re.sub(r"^\d+[\.\)]\s*", "", folder_hint)

    if doc_type == "ncert":
        subject, family = config.canonical_subject(folder_hint, path.stem)
    elif doc_type == "prelims_pyq":
        subject, family = config.canonical_subject(re.sub(r"upsc|prelims|pyq|[-_]", " ", name))
    else:
        subject, family = "Mains GS", "Mains"
    class_level = 0
    m = re.search(r"class[\s_\-]*(\d{1,2})", name) or re.search(r"\b(\d{1,2})(?:th|st|nd)\b", name)
    if m:
        class_level = int(m.group(1))
    else:
        m = re.search(r"(?:^|[^a-z0-9])(xii|xi|ix|x)(?:[^a-z0-9]|$)", name)
        if m:
            class_level = _ROMAN[m.group(1)]
    part = ""
    m = re.search(r"part[\s_\-]*([0-9ivx]+)", name)
    if m:
        part = m.group(1)
    gs_paper = 0
    if doc_type == "mains_pyq":
        m = re.search(r"paper[\s_\-]*(\d)", name)
        gs_paper = int(m.group(1)) if m else 0
    relevance = {"ncert": "CSE Prelims+Mains foundation; CAPF Paper-I/II",
                 "prelims_pyq": "CSE Prelims GS-I; CAPF Paper-I (objective)",
                 "mains_pyq": "CSE Mains GS; CAPF Paper-II analytical"}[doc_type]
    return dict(doc_type=doc_type, subject=subject, subject_family=family, class_level=class_level,
                part=part, gs_paper=gs_paper, exam_relevance=relevance)


# =========================================================================== OCR (cached + parallel)

def ocr_available() -> tuple[bool, str]:
    """Check Tesseract CLI availability without importing pytesseract."""
    if config.OCR_BACKEND == "none":
        return False, "OCR disabled (UPSC_OCR=none)"

    import shutil
    import subprocess

    cmd = config.TESSERACT_CMD or shutil.which("tesseract")

    if not cmd:
        return False, "Tesseract executable not found in PATH"

    try:
        result = subprocess.run(
            [cmd, "--version"],
            capture_output=True,
            text=True,
            timeout=15
        )
        if result.returncode != 0:
            return False, result.stderr.strip()

        return True, ""
    except Exception as e:
        return False, f"{type(e).__name__}: {e}"



def needs_ocr(page, txt: str) -> bool:
    """Scanned pages, garbled font maps, and image-only pages with a caption."""
    t = txt.strip()
    if len(t) < config.MIN_TEXT_CHARS_PER_PAGE:
        return True
    letters = sum(ch.isalpha() for ch in t)
    if letters / len(t) < 0.45:
        return True
    if t.count("\ufffd") / len(t) > 0.02:
        return True
    if len(t) > 200 and len(re.findall(r"[A-Za-z]{3,}", t)) < 15:
        return True
    try:
        if len(t) < 250 and page.get_images():
            return True
    except Exception:
        pass
    return False



def _ocr_worker(args):
    """Render PDF pages with PyMuPDF and OCR using Tesseract CLI."""
    import subprocess
    import shutil
    import pymupdf

    path, pnos, dpi, lang, tcmd, cache_dir = args

    cmd = tcmd or shutil.which("tesseract")

    if not cmd:
        raise RuntimeError("Tesseract executable not found")

    doc = pymupdf.open(path)
    out = {}
    cache = Path(cache_dir)

    try:
        for p in pnos:
            image_path = cache / f".{p}.ocr.png"

            try:
                page = doc[p - 1]

                pix = page.get_pixmap(
                    dpi=dpi,
                    colorspace=pymupdf.csGRAY,
                    alpha=False
                )

                pix.save(str(image_path))

                result = subprocess.run(
                    [
                        cmd,
                        str(image_path),
                        "stdout",
                        "-l", lang,
                        "--oem", "1",
                        "--psm", "3"
                    ],
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=180
                )

                if result.returncode != 0:
                    raise RuntimeError(
                        f"Tesseract failed on page {p}: "
                        f"{result.stderr.strip()}"
                    )

                txt = result.stdout

                (cache / f"{p}.txt").write_text(
                    txt,
                    encoding="utf-8"
                )

                out[p] = txt

            finally:
                if image_path.exists():
                    image_path.unlink()

    finally:
        doc.close()

    return out



def run_ocr(path: Path, sha: str, pages: list[int], workers: int, dpi: int) -> tuple[dict[int, str], int]:
    """Returns ({page: text}, number_of_pages_that_could_not_be_ocred)."""
    cache = config.OCR_CACHE_DIR / f"{sha[:16]}_{dpi}"
    cache.mkdir(parents=True, exist_ok=True)
    out, todo = {}, []
    for p in pages:
        f = cache / f"{p}.txt"
        if f.exists():
            out[p] = f.read_text(encoding="utf-8")
        else:
            todo.append(p)
    if not todo:
        return out, 0
    ok, why = ocr_available()
    if not ok:
        print(f"   [ocr] UNAVAILABLE - {len(todo)} page(s) need OCR but cannot get it ({why})")
        return out, len(todo)
    print(f"   [ocr] {len(todo)} page(s) to OCR with {workers} worker(s) at {dpi} dpi ({len(out)} cached)")
    workers = max(1, min(workers, len(todo)))
    nb = workers * 3
    batches = [todo[i::nb] for i in range(nb) if todo[i::nb]]
    jobs = [(str(path), b, dpi, config.OCR_LANG, config.TESSERACT_CMD, str(cache)) for b in batches]
    try:
        from tqdm import tqdm
        bar = tqdm(total=len(todo), unit="pg", leave=False)
    except ImportError:
        bar = None
    if workers == 1:
        for j in jobs:
            r = _ocr_worker(j)
            out.update(r)
            bar and bar.update(len(r))
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for r in ex.map(_ocr_worker, jobs):
                out.update(r)
                bar and bar.update(len(r))
    bar and bar.close()
    return out, 0


def clean_text(t: str) -> str:
    t = t.replace("\u00ad", "").replace("\r", "")
    t = re.sub(r"-\n(?=[a-z])", "", t)
    t = re.sub(r"Reprint\s*\d{4}\s*-\s*\d{2,4}", "", t, flags=re.I)
    t = "\n".join(ln.rstrip() for ln in t.split("\n") if not re.fullmatch(r"\s*\d{1,3}\s*", ln))
    return re.sub(r"\n{3,}", "\n\n", t).strip()

def _looks_garbled(text: str) -> bool:
    import unicodedata

    if not text.strip():
        return False

    suspicious = sum(
        1 for c in text
        if unicodedata.category(c)[0] in {"S", "C"}
        and not c.isspace()
    )

    return suspicious / len(text) > 0.05

def extract_pages(doc, path: Path, sha: str, workers: int, dpi: int) -> tuple[list[tuple[int, str]], dict]:
    native, need = [], []
    for i, page in enumerate(doc, 1):
        t = page.get_text("text") or ""
        native.append(t)
        if config.OCR_BACKEND != "none" and needs_ocr(page, t):
            need.append(i)
    ocr, missing = ({}, 0)
    if need:
        ocr, missing = run_ocr(path, sha, need, workers, dpi)
    pages, ocr_used = [], 0
    for i, t in enumerate(native, 1):
        o = ocr.get(i, "")
        use = t
        if o.strip() and (
            len(o.strip()) > max(
                len(t.strip()) * 1.3,
                config.MIN_TEXT_CHARS_PER_PAGE
            )
            or (
                _looks_garbled(t)
                and len(o.strip()) >= max(80, len(t.strip()) * 0.35)
            )
        ):
            use, ocr_used = o, ocr_used + 1
        pages.append((i, clean_text(use)))
    empty = sum(1 for _, t in pages if len(t) < config.MIN_TEXT_CHARS_PER_PAGE)
    stats = dict(pages=len(pages), ocr_candidates=len(need), ocr_used=ocr_used, ocr_missing=missing,
                 empty_pages=empty, chars=sum(len(t) for _, t in pages))
    return pages, stats


# =========================================================================== NCERT chunking
_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\u201c\"(\u2018'])")
_SECTION_RE = re.compile(r"^\d{1,2}\.\d{1,2}(?:\.\d{1,2})?\s+[A-Z].{2,90}$")
_SMALL = {"of", "and", "the", "in", "to", "a", "an", "for", "on", "from", "with", "by", "as", "at"}
_NONCONTENT = re.compile(r"^\W*(front\s*matter|foreword|preface|contents?|table of contents|index|glossary|"
                         r"acknowledg|about this book|notes?\s+(to|for)\s+(the\s+)?teachers?|textbook development|"
                         r"cover|title page|reprint|appendix|bibliography|references|answers?\b|syllabus|"
                         r"rationali[sz]ed)", re.I)


def is_content_title(title: str) -> bool:
    return not _NONCONTENT.match(title.strip())


def is_heading(line: str) -> bool:
    if len(line) > 90 or len(line) < 4 or (line.endswith((".", ",", ";", ":")) and not line.isupper()):
        return False
    if _SECTION_RE.match(line):
        return True
    if line.isupper() and len(line.split()) <= 10 and re.search(r"[A-Z]{3}", line):
        return True
    words = line.split()
    if 2 <= len(words) <= 8 and line[0].isupper():
        caps = sum(1 for w in words if w[0].isupper() or w.lower() in _SMALL)
        return caps == len(words) and not re.search(r"\d{3,}", line)
    return False


def chunk_section_aware(pages: list[tuple[int, str]], base_topic: str) -> list[dict]:
    chunks: list[dict] = []
    section = base_topic
    buf: list[tuple[str, int]] = []
    new_chars = 0
    pending, pending_page = "", 1

    def buf_len() -> int:
        return sum(len(s) + 1 for s, _ in buf)

    def flush(overlap: bool):
        nonlocal buf, new_chars
        if not buf or new_chars == 0:
            return
        body = " ".join(s for s, _ in buf).strip()
        text = body if section == base_topic else f"{section}\n{body}"
        chunks.append(dict(text=text, page_start=buf[0][1], page_end=buf[-1][1], section=section))
        keep: list[tuple[str, int]] = []
        if overlap:
            total = 0
            for s, p in reversed(buf):
                total += len(s)
                if total > config.CHUNK_OVERLAP_CHARS:
                    break
                keep.insert(0, (s, p))
        buf, new_chars = keep, 0

    def add_sentence(s: str, page: int):
        nonlocal new_chars
        buf.append((s, page))
        new_chars += len(s)
        if buf_len() >= config.CHUNK_CHARS:
            flush(True)

    for page, text in pages:
        for raw in text.split("\n"):
            line = raw.strip()
            if not line:
                continue
            if is_heading(line):
                if pending.strip():
                    add_sentence(pending.strip(), pending_page)
                    pending = ""
                if new_chars >= config.MIN_CHUNK_CHARS:
                    flush(False)
                    buf.clear()
                section = line[:90]
                continue
            if not pending:
                pending_page = page
            pending = (pending + " " + line).strip() if pending else line
            parts = _SENT_SPLIT.split(pending)
            for s in parts[:-1]:
                add_sentence(s.strip(), page)
            pending = parts[-1]
    if pending.strip():
        add_sentence(pending.strip(), pages[-1][0] if pages else 1)
    flush(False)
    if len(chunks) > 1 and len(chunks[-1]["text"]) < config.MIN_CHUNK_CHARS // 2:
        last = chunks.pop()
        chunks[-1]["text"] += " " + last["text"]
        chunks[-1]["page_end"] = last["page_end"]
    return chunks


# =========================================================================== chapter detection
_WORD_NUM = r"(?:\d{1,2}|[ivxlc]{1,5}|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)"
_CH_RE = re.compile(rf"^(?:chapter|unit|lesson)\s+{_WORD_NUM}\b[\s:.\-–]*(.*)$", re.I)


def _toc_spans(doc, n_pages: int) -> list[tuple[str, int, int]]:
    toc = doc.get_toc()
    for level in (1, 2):
        ent = [t for t in toc if t[0] == level]
        starts = [t[2] for t in ent]
        if len(ent) >= 3 and starts == sorted(starts):
            dedup, seen = [], set()
            for _, title, pg in ent:
                if pg not in seen and 1 <= pg <= n_pages:
                    seen.add(pg)
                    dedup.append((title.strip(), pg))
            if len(dedup) >= 3:
                spans = []
                for i, (title, pg) in enumerate(dedup):
                    end = dedup[i + 1][1] - 1 if i + 1 < len(dedup) else n_pages
                    spans.append((title, pg, max(pg, end)))
                if dedup[0][1] > 1:
                    spans.insert(0, ("Front matter", 1, dedup[0][1] - 1))
                return spans
    return []


def _is_plausible_chapter_tail(tail: str) -> bool:
    if not tail:
        return True
    # Reject prose sentences like "Chapter I is on the French Revolution. Today..."
    if tail[0].islower():
        return False
    if len(tail) > 90 or re.search(r"[.!?]\s+\S", tail):
        return False
    return True


def _regex_spans(pages: list[tuple[int, str]]) -> list[tuple[str, int, int]]:
    heads: list[tuple[str, int]] = []
    for pno, text in pages:
        lines = [ln.strip() for ln in text.split("\n") if ln.strip()][:8]
        for j, ln in enumerate(lines):
            m = _CH_RE.match(ln)
            if m and _is_plausible_chapter_tail(m.group(1).strip()):
                tail = m.group(1).strip() or (lines[j + 1] if j + 1 < len(lines) else "")
                parts = ln.split()
                heads.append((f"{parts[0].title()} {parts[1]} - {tail}"[:100].strip(" -"), pno))
                break
    dedup: list[tuple[str, int]] = []
    for t, p in heads:
        if not dedup or (p != dedup[-1][1] and t != dedup[-1][0]):
            dedup.append((t, p))
    if len(dedup) < 2:
        return []
    spans = []
    for i, (t, p) in enumerate(dedup):
        end = dedup[i + 1][1] - 1 if i + 1 < len(dedup) else pages[-1][0]
        spans.append((t, p, max(p, end)))
    if dedup[0][1] > 1:
        spans.insert(0, ("Front matter", 1, dedup[0][1] - 1))
    return spans


def chapter_spans(doc, pages, path: Path) -> tuple[list[tuple[str, int, int]], str]:
    n = len(pages)
    if config.CHAPTER_OVERRIDES.exists():
        ov = json.loads(config.CHAPTER_OVERRIDES.read_text(encoding="utf-8-sig"))
        if path.name in ov:
            return [(t, int(a), int(b)) for t, a, b in ov[path.name]], "override"
    spans = _toc_spans(doc, n)
    if spans:
        return spans, "toc"
    spans = _regex_spans(pages)
    if spans:
        return spans, "regex"
    return [(path.stem, 1, n)], "none"


# =========================================================================== PYQ splitting
_Q_START = re.compile(r"(?m)^[ \t]*(Q(?:uestion)?\.?[ \t]*)?(\d{1,3})[ \t]*(?:[\.\):]|(?=[ \t]*\())[ \t]*(?=\S)")
_HAS_OPTS = re.compile(r"(?:^|\s)\(?[cd][\)\.][ \t]")
_YEAR = re.compile(r"\b(19[89]\d|20[0-3]\d)\b")


def split_questions(full_text: str, page_of: list[tuple[int, int]], mains: bool) -> list[dict]:
    def page_at(off: int) -> int:
        pg = 1
        for o, p in page_of:
            if o <= off:
                pg = p
            else:
                break
        return pg

    starts, last = [], 0
    for m in _Q_START.finditer(full_text):
        has_q = bool(m.group(1))
        num, off = int(m.group(2)), m.start()
        if not starts:
            ok = has_q or num <= 3
        else:
            prev = full_text[starts[-1][0]:off]
            prev_ok = (mains and len(prev) > 25) or _HAS_OPTS.search(prev) or re.search(r"\bAns", prev)
            if has_q:
                ok = bool(prev_ok)
            else:
                ok = bool(prev_ok) and (last < num <= last + (3 if mains else 6) or num == 1)
        if ok:
            starts.append((off, num))
            last = num
    items = []
    for i, (off, num) in enumerate(starts):
        end = starts[i + 1][0] if i + 1 < len(starts) else len(full_text)
        raw = full_text[off:end].strip()
        if len(raw) < 20:
            continue
        ym = re.search(r"\bUPSC\s+(19[89]\d|20[0-3]\d)\b", raw, re.I) or _YEAR.search(raw)
        items.append(dict(text=raw, q_no=num, page_start=page_at(off), page_end=page_at(max(off, end - 1)),
                          year=int(ym.group(1)) if ym else 0))
    return items


def build_pyq_items(pages: list[tuple[int, str]], mains: bool) -> tuple[list[dict], dict]:
    """Split into question items; pull answers from inline text or from trailing key tables."""
    lines = [(p, ln) for p, t in pages for ln in t.split("\n")]
    blocks = [] if mains else extract_key_blocks([ln for _, ln in lines])
    drop = {i for _, idxs in blocks for i in idxs}
    kept = [(p, ln) for i, (p, ln) in enumerate(lines) if i not in drop]
    full, offs, cur_p = "", [], None
    for p, ln in kept:
        if p != cur_p:
            offs.append((len(full), p))
            cur_p = p
        full += ln + "\n"
    items = split_questions(full, offs, mains)

    runs, prev = [], 0
    for it in items:                       # numbering restarts => a new year/section
        if not runs or it["q_no"] <= prev:
            runs.append([])
        runs[-1].append(it)
        prev = it["q_no"]
    keymaps = [b[0] for b in blocks]
    mapping: list = [None] * len(runs)
    if len(keymaps) == len(runs):
        mapping = keymaps
    elif len(keymaps) == 1 and runs:
        mapping[0] = keymaps[0]
    stats = dict(key_blocks=len(blocks), runs=len(runs))
    for run, km in zip(runs, mapping):
        for it in run:
            it["_key"] = (km or {}).get(it["q_no"])
    return items, stats


# =========================================================================== per-file build
def build_chunks(path: Path, sha: str, workers: int, dpi: int) -> tuple[list[dict], dict]:
    import fitz
    info = classify(path)
    doc = fitz.open(str(path))
    pages, st = extract_pages(doc, path, sha, workers, dpi)
    base = dict(info, source_file=path.name, source_path=str(path))
    pid = hashlib.sha1(str(path).encode()).hexdigest()[:10]
    out: list[dict] = []
    st.update(file=path.name, doc_type=info["doc_type"], subject=info["subject"], family=info["subject_family"],
              class_level=info["class_level"], part=info["part"], gs_paper=info["gs_paper"])

    def emit(text, extra):
        meta = dict(base, **extra)
        meta["chunk_index"] = len(out)
        out.append(dict(id=f"{pid}-{len(out):05d}", text=text, meta=meta))

    if info["doc_type"] == "ncert":
        spans, how = chapter_spans(doc, pages, path)
        st["chapter_method"] = how
        st["chapters"] = []
        for title, p1, p2 in spans:
            content = is_content_title(title)
            sel = [(p, t) for p, t in pages if p1 <= p <= p2]
            chs = chunk_section_aware(sel, title)
            st["chapters"].append(dict(title=title, p1=p1, p2=p2, content=content, chunks=len(chs)))
            for ch in chs:
                emit(ch["text"], dict(chapter_or_topic=title, section=ch["section"], page_start=ch["page_start"],
                                      page_end=ch["page_end"], atomic=False, is_content=int(content)))
    else:
        mains = info["doc_type"] == "mains_pyq"
        items, kst = build_pyq_items(pages, mains)
        st.update(kst)
        if len(items) >= 3:
            n4 = n_ans = n_exp = conflicts = 0
            for it in items:
                text = it["text"]
                parsed = None if mains else parse_question_text(text)
                ans, src = None, "none"
                if parsed:
                    n4 += 1
                    n_exp += bool(parsed["explanation"])
                    if parsed["answer"]:
                        ans, src = parsed["answer"], "inline"
                key = it.get("_key")
                if key and not ans:
                    ans, src = key, "keytable"
                    text += f"\nAns: ({key})"
                elif key and ans and key != ans:
                    conflicts += 1
                n_ans += bool(ans)
                fam = info["subject_family"]
                if mains:
                    fam = max(config.TOPIC_KEYWORDS, key=lambda f: sum(
                        text.lower().count(k) for t in config.TOPIC_KEYWORDS[f].values() for k in t))
                    topic = f"GS-{info['gs_paper']} | " + config.tag_topic(fam, text)
                else:
                    topic = config.tag_topic(fam, text)
                emit(text, dict(chapter_or_topic=topic, section=f"Q{it['q_no']}", q_no=it["q_no"], year=it["year"],
                                page_start=it["page_start"], page_end=it["page_end"], atomic=True, topic_family=fam,
                                answer=ans or "", answer_src=src, n_options=4 if parsed else 0,
                                has_expl=bool(parsed and parsed["explanation"]), is_content=1))
            qn = [m["meta"]["q_no"] for m in out]
            st.update(items=len(items), parsed_4opt=n4, with_answer=n_ans, with_expl=n_exp, answer_conflicts=conflicts,
                      dup_qno=len(qn) - len(set(qn)), longest=max(len(c["text"]) for c in out),
                      avg_len=sum(len(c["text"]) for c in out) // len(out))
        else:
            print("   (few question markers found - falling back to paragraph chunks)")
            st["fallback_paragraphs"] = True
            for ch in chunk_section_aware(pages, path.stem):
                emit(ch["text"], dict(chapter_or_topic=path.stem, section=ch["section"], page_start=ch["page_start"],
                                      page_end=ch["page_end"], atomic=False, is_content=1))
    doc.close()
    st["chunks"] = len(out)
    return out, st


# =========================================================================== indexing
def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def _sanitize(meta: dict) -> dict:
    return {k: (v if isinstance(v, (str, int, float, bool)) else str(v)) for k, v in meta.items() if v is not None}


def _embed_text(c: dict) -> str:
    m = c["meta"]
    return f"{m['chapter_or_topic']} | {c['text']}" if m["doc_type"] == "ncert" else c["text"]


def index_file(path: Path, sha: str, db: ChunkDB, coll, workers: int, dpi: int) -> dict:
    old_ids = db.delete_source(str(path))
    for i in range(0, len(old_ids), 500):
        coll.delete(ids=old_ids[i:i + 500])
    chunks, st = build_chunks(path, sha, workers, dpi)
    if chunks:
        db.add_many(chunks)
        for i in range(0, len(chunks), 256):
            part = chunks[i:i + 256]
            coll.upsert(ids=[c["id"] for c in part], documents=[c["text"] for c in part],
                        embeddings=embed_documents([_embed_text(c) for c in part]),
                        metadatas=[_sanitize(c["meta"]) for c in part])
    return st


def print_stats(db: ChunkDB):
    print(f"\nTotal chunks: {db.count()}")
    print(f"{'doc_type':<13}{'subject':<24}{'chunks':>8}{'files':>7}")
    for dt, sub, n, f in db.stats():
        print(f"{dt:<13}{sub:<24}{n:>8}{f:>7}")


def load_manifest() -> dict:
    return json.loads(config.MANIFEST.read_text()) if config.MANIFEST.exists() else {}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--reindex", action="store_true")
    ap.add_argument("--only")
    ap.add_argument("--stats", action="store_true")
    ap.add_argument("--prune", action="store_true")
    ap.add_argument("--no-ocr", action="store_true")
    ap.add_argument("--workers", type=int, default=config.OCR_WORKERS, help="parallel OCR processes")
    ap.add_argument("--dpi", type=int, default=config.OCR_DPI)
    ap.add_argument("--no-link", action="store_true", help="skip PYQ -> chapter linking")
    ap.add_argument("--link-only", action="store_true")
    args = ap.parse_args(argv)
    if args.no_ocr:
        config.OCR_BACKEND = "none"

    db = ChunkDB()
    if args.stats:
        print_stats(db)
        return
    coll = get_collection()
    if args.link_only:
        import link_pyqs
        link_pyqs.run(db, coll)
        return

    ok, why = ocr_available()
    print(f"[ingest] OCR: {'ready' if ok else 'NOT available - ' + why}")
    files, missing = read_file_list()
    print(f"[ingest] {len(files)} PDFs resolved from file list; {len(missing)} missing")
    for m in missing:
        print(f"   MISSING: {m}")
    if args.only:
        files = [f for f in files if args.only.lower() in str(f).lower()]

    manifest = load_manifest()
    t0, done, skipped, total_chunks = time.time(), 0, 0, 0
    seen_hash: dict[str, Path] = {}
    for n, path in enumerate(files, 1):
        key = str(path)
        sha = file_sha256(path)
        if sha in seen_hash:
            print(f"[{n}/{len(files)}] DUPLICATE of {seen_hash[sha].name}: skipping {path.name}")
            ids = db.delete_source(key)
            for i in range(0, len(ids), 500):
                coll.delete(ids=ids[i:i + 500])
            manifest.pop(key, None)
            continue
        seen_hash[sha] = path
        prev = manifest.get(key, {})
        if not args.reindex and prev.get("sha256") == sha and prev.get("version") == config.INGEST_VERSION:
            skipped += 1
            print(f"[{n}/{len(files)}] skip (unchanged) {path.name}")
            continue
        print(f"[{n}/{len(files)}] ingesting {path.name}")
        try:
            st = index_file(path, sha, db, coll, args.workers, args.dpi)
        except Exception as e:
            print(f"   ERROR: {type(e).__name__}: {e}")
            continue
        manifest[key] = dict(sha256=sha, version=config.INGEST_VERSION, ts=time.strftime("%F %T"), stats=st)
        config.MANIFEST.write_text(json.dumps(manifest, indent=2))
        done += 1
        total_chunks += st["chunks"]
        if st["doc_type"] != "ncert":
            extra = f" | questions {st.get('items', 0)}, with answer {st.get('with_answer', 0)}"
        else:
            extra = f" | chapters via {st.get('chapter_method')}: {sum(c['content'] for c in st.get('chapters', []))}"
        print(f"   -> {st['chunks']} chunks, {st['pages']} pages, OCR used on {st['ocr_used']}{extra}")

    if args.prune:
        listed = {str(f) for f in files}
        for src in db.sources():
            if src not in listed:
                ids = db.delete_source(src)
                coll.delete(ids=ids)
                manifest.pop(src, None)
                print(f"[ingest] pruned {src}")
        config.MANIFEST.write_text(json.dumps(manifest, indent=2))

    print(f"\n[ingest] done in {time.time() - t0:.0f}s: {done} ingested, {skipped} unchanged, {total_chunks} new chunks")
    if not args.no_link and (done or args.reindex):
        import link_pyqs
        link_pyqs.run(db, coll)
    print_stats(db)
    print("\nNext: python audit_index.py")


if __name__ == "__main__":
    main()
