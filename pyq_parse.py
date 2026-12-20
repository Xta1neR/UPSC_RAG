"""
pyq_parse.py - ONE parser for question items, used by ingest (validation + metadata) and by the engine.
Handles: (a)/a)/a./A) option styles, inline 'Ans: c' / 'Correct Answer: (c)' / 'Option (c) is correct',
explanations, and trailing answer-key tables ('1-c 2-a ...').
"""
from __future__ import annotations

import re

_QNUM_PREFIX = re.compile(r"^\s*(?:Q(?:uestion)?\.?\s*)?\d{1,3}\s*(?:[\.\):]|(?=\())\s*", re.I)

ANS_RES = [
    re.compile(r"(?:^|\s)(?:Ans(?:wer)?|Correct\s+(?:Answer|Option|Choice)|Key)\s*[:\.\-–=)]*\s*(?:Option\s*)?\(?([a-dA-D])\b"),
    re.compile(r"(?:^|\s)(?:Option|Choice)\s*\(?([a-dA-D])\)?\s+is\s+(?:the\s+)?(?:correct|right)", re.I),
    re.compile(r"(?:^|\s)Sol(?:ution)?\.?\s*[:\-–]?\s*(?:Option\s*)?\(([a-dA-D])\)"),
]
EXP_RE = re.compile(r"(?:Explanation|Exp\.?|Solution|Sol\.?|Rationale)\s*[:\.\-–]?\s*", re.I)

# a line made only of 'number - letter' pairs, e.g. "1-c 2-a 3-d" / "1. (b)  2. (d)"
KEYPAIR = re.compile(r"(\d{1,3})\s*[-–.:)]*\s*\(?([a-dA-D])\)?(?![a-zA-Z])")


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def find_answer(text: str, start: int = 0) -> tuple[str | None, int, int]:
    """Return (letter, match_start, match_end) of the first answer marker after `start`."""
    best = None
    for rx in ANS_RES:
        m = rx.search(text, start)
        if m and (best is None or m.start() < best.start()):
            best = m
    if best:
        return best.group(1).lower(), best.start(), best.end()
    return None, -1, -1


_FOOTER_RE = re.compile(r"\s*(?:UPSC\s+(?:19|20)\d{2}\b.*|UnlockIAS\s*\|.*|www\.unlockias\.in\S*.*)$", re.I)


def _clean_explanation(raw: str, explicit: bool) -> str:
    s = _FOOTER_RE.sub("", raw).strip(" )].:-–")
    if not explicit and (len(s) < 15 or "›" in s[:60]):
        return ""
    return s


def parse_question_text(raw: str) -> dict | None:
    """-> dict(stem, options{a..d}, answer|None, explanation) or None if 4 ordered options are not found."""
    norm = normalize(raw)
    # Don't strip '1.' if '2.' also appears (that's Statement 1 of a multi-statement UPSC question, not Q1.)
    if re.match(r"^\s*1\.\s+", norm) and re.search(r"\s2\.\s+", norm):
        text = norm
    else:
        text = _QNUM_PREFIX.sub("", norm, count=1)
    pos, start = [], 0
    for letter in "abcd":
        m = re.compile(rf"(?:^|\s)\(?{letter}[\)\.]\s+", re.I).search(text, start)
        if not m:
            return None
        pos.append((letter, m.start(), m.end()))
        start = m.end()
    stem = text[:pos[0][1]].strip()
    if len(stem) < 8:
        return None
    tail = pos[3][2]
    ans, a_s, a_e = find_answer(text, tail)
    em = EXP_RE.search(text, tail)
    cut = min([x for x in (a_s if ans else -1, em.start() if em else -1) if x >= 0] or [len(text)])
    options = {}
    for i, (letter, _, e) in enumerate(pos):
        end = pos[i + 1][1] if i < 3 else cut
        options[letter] = text[e:end].strip()
    if em:
        explanation = _clean_explanation(text[em.end():], explicit=True)
    elif ans:
        explanation = _clean_explanation(text[a_e:], explicit=False)
    else:
        explanation = ""
    return dict(stem=stem, options=options, answer=ans, explanation=explanation)


def extract_key_blocks(lines: list[str]) -> list[tuple[dict, list[int]]]:
    """Find answer-key tables in a list of text lines.
    Returns [(mapping {qno: letter}, [line indexes that belong to the block])]."""
    blocks: list[tuple[dict, list[int]]] = []
    cur: dict = {}
    cur_idx: list[int] = []

    def flush():
        nonlocal cur, cur_idx
        if len(cur) >= 5:
            blocks.append((cur, cur_idx))
        cur, cur_idx = {}, []

    for i, ln in enumerate(lines):
        pairs = KEYPAIR.findall(ln)
        leftover = KEYPAIR.sub("", ln).strip(" ,;|\t.-–")
        if pairs and not leftover and (len(pairs) >= 3 or cur):
            for n, l in pairs:
                cur[int(n)] = l.lower()
            cur_idx.append(i)
        elif not ln.strip() and cur:
            continue                      # blank line inside a key block
        else:
            flush()
    flush()
    return blocks
