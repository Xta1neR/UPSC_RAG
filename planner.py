"""
planner.py - 75-day schedule generator + tracker, and revision-mode scheduler (day 76+).

Day types in the sprint:
  * exam  : days 15, 30, 45, 60, 75 (Quarterly Grand Exam every 15 days)
  * dpp   : every 7th day (Weekly 6-DPP pack) -> 10 packs in 75 days
  * study : everything else (60 days) - NCERT chapters, weight-balanced by chunk count,
            plus daily summary, topic-matched Prelims PYQs and 1 Mains writing question each day.
"""
from __future__ import annotations

import config
from retriever import ChunkDB
from state_manager import StateManager


def day_kind(day: int) -> str:
    if day <= config.SPRINT_DAYS:
        if day in config.EXAM_DAYS:
            return "exam"
        # Avoid back-to-back DPP -> Grand Exam clustering (skip DPP within 3 days before an exam)
        if day % config.DPP_EVERY == 0 and not any(0 < ex - day <= 3 for ex in config.EXAM_DAYS):
            return "dpp"
        return "study"
    if (day - config.SPRINT_DAYS) % config.REVISION_EXAM_EVERY == 0:
        return "exam"
    if day % config.DPP_EVERY == 0:
        return "dpp"
    return "revision"


def block_of(day: int) -> int:
    return (min(day, config.SPRINT_DAYS) - 1) // config.BLOCK_DAYS + 1


def _split_large_chapters(chapters: list[dict], target_units: int) -> list[dict]:
    """Split book-level or very large chapters into page-range study units so every study day has balanced reading."""
    total_w = sum(c["n"] for c in chapters) or 1
    unit_chunks = max(22, round((total_w / max(1, target_units)) * 0.85))
    out: list[dict] = []
    for c in chapters:
        n_parts = max(1, round(c["n"] / unit_chunks))
        if n_parts == 1 or c["pe"] <= c["ps"]:
            out.append(dict(c, orig_chapter=c["chapter"], page_start=c["ps"], page_end=c["pe"]))
            continue
        span = c["pe"] - c["ps"] + 1
        n_parts = min(n_parts, span)
        for p_idx in range(n_parts):
            ps = c["ps"] + (p_idx * span) // n_parts
            pe = c["ps"] + ((p_idx + 1) * span) // n_parts - 1
            if p_idx == n_parts - 1:
                pe = c["pe"]
            out.append(dict(
                c,
                orig_chapter=c["chapter"],
                chapter=f"{c['chapter']} (Part {p_idx + 1}/{n_parts}: pp. {ps}–{pe})",
                ps=ps,
                pe=pe,
                page_start=ps,
                page_end=pe,
                n=max(1, round(c["n"] / n_parts)),
            ))
    return out


def _chapter_priority(c: dict) -> tuple:
    """Order chapters within a subject by UPSC relevance (Indian/core books before peripheral/world chapters)."""
    fam = c["subject_family"]
    cl = int(c.get("class_level") or 0)
    ch = c.get("chapter", "").lower()
    sf = c.get("source_file", "").lower()
    if fam == "Polity":
        # Class 11 Constitution at Work first, then 11 Part 2, 12, 10, 9
        rank = {11: 0, 12: 1, 10: 2, 9: 3}.get(cl, 4)
        part = 0 if "part-1" in sf else 1
        return (rank, part, c.get("ps", 0))
    if fam == "History":
        # Indian History (Class 12 Themes Part 1-3) first, then Class 10, 9; deleted/low-yield Cricket/Clothing last
        low_yield = 1 if ("cricket" in ch or "clothing" in ch) else 0
        rank = {12: 0, 10: 1, 9: 2, 11: 3}.get(cl, 4)
        return (low_yield, rank, sf, c.get("ps", 0))
    if fam == "Geography":
        rank = {11: 0, 12: 1, 9: 2, 10: 3}.get(cl, 4)
        return (rank, sf, c.get("ps", 0))
    if fam == "Economy":
        rank = {11: 0, 12: 1, 10: 2, 9: 3}.get(cl, 4)
        return (rank, sf, c.get("ps", 0))
    return (cl, sf, c.get("ps", 0))


def _is_ecology_chapter(c: dict) -> bool:
    ch = c.get("chapter", "").lower()
    return c.get("subject_family") == "Science & Technology" and any(
        k in ch for k in ("organisms and populations", "ecosystem", "biodiversity", "environmental issues")
    )


def build_plan(state: StateManager, db: ChunkDB | None = None) -> list[dict]:
    """Distribute every ingested NCERT chapter over the sprint's study days (weight = chunk count),
    in config.SUBJECT_ORDER, so the full corpus gets a balanced first pass by Day 75."""
    db = db or ChunkDB()
    all_raw = db.list_chapters()
    by_fam: dict[str, list[dict]] = {}
    for c in all_raw:
        fam = "Environment & Ecology" if _is_ecology_chapter(c) else c["subject_family"]
        c_copy = dict(c, subject_family=fam)
        by_fam.setdefault(fam, []).append(c_copy)

    raw_chapters: list[dict] = []
    for fam in config.SUBJECT_ORDER:
        raw_chapters += sorted(by_fam.pop(fam, []), key=_chapter_priority)
    for fam in sorted(by_fam):
        raw_chapters += sorted(by_fam[fam], key=_chapter_priority)

    study_days = [d for d in range(1, config.SPRINT_DAYS + 1) if day_kind(d) == "study"]
    chapters = _split_large_chapters(raw_chapters, len(study_days)) if raw_chapters else []
    buckets: dict[int, list[dict]] = {d: [] for d in study_days}
    if chapters:
        total_w = sum(c["n"] for c in chapters) or 1
        target = total_w / len(study_days)
        cum = 0.0
        for c in chapters:
            mid = cum + c["n"] / 2.0
            slot = min(int(mid / target), len(study_days) - 1)
            buckets[study_days[slot]].append(c)
            cum += c["n"]

    rows, last_fam = [], config.SUBJECT_ORDER[0]
    for d in range(1, config.SPRINT_DAYS + 1):
        kind = day_kind(d)
        row = dict(day=d, kind=kind, block=block_of(d), items=[], note="")
        if kind == "study":
            items = buckets[d]
            if items:
                row["items"] = [dict(subject=c["subject"], subject_family=c["subject_family"],
                                     class_level=c["class_level"], source_file=c["source_file"],
                                     chapter=c["chapter"], orig_chapter=c.get("orig_chapter", c["chapter"]),
                                     page_start=c.get("page_start", c["ps"]), page_end=c.get("page_end", c["pe"]),
                                     pages=f'{c["ps"]}-{c["pe"]}', n_chunks=c["n"])
                                for c in items]
                last_fam = items[-1]["subject_family"]
            else:
                row["kind"] = "pyq_focus"
                row["note"] = f"Light day: PYQ consolidation for {last_fam} (no new chapter allocated)."
            fams = list(dict.fromkeys(i["subject_family"] for i in row["items"])) or [last_fam]
            row["pyq_families"] = fams
            row["mains_papers"] = sorted({p for f in fams for p in config.MAINS_PAPERS_FOR.get(f, [1])})
        elif kind == "dpp":
            row["note"] = "Weekly 6-DPP pack: 6 DPP sheets from the last 6 study days; attempt + submit for grading."
        else:
            q_num = config.EXAM_DAYS.index(d) + 1 if d in config.EXAM_DAYS else block_of(d)
            suffix = " / Final Grand Exam" if d == config.SPRINT_DAYS else ""
            row["note"] = f"Quarter-{q_num} Grand Exam (Days {max(1, d - config.BLOCK_DAYS + 1)}–{d}){suffix}"
        rows.append(row)
    state.save_plan(rows)
    state.log_event("plan_built", chapters=len(chapters), study_days=len(study_days))
    return rows


def _plan_is_stale(state: StateManager) -> bool:
    if not state.plan_exists():
        return True
    d1 = state.get_plan_day(1)
    if not d1 or not d1.get("items"):
        return True
    for d in config.EXAM_DAYS:
        row = state.get_plan_day(d)
        if not row or row.get("kind") != "exam":
            return True
    return False


def plan_for_day(state: StateManager, day: int) -> dict:
    if day <= config.SPRINT_DAYS:
        if _plan_is_stale(state):
            build_plan(state)
        return state.get_plan_day(day) or dict(day=day, kind=day_kind(day), items=[], note="")
    return revision_plan(state, day)


def revision_plan(state: StateManager, day: int, per_day: int = 4) -> dict:
    """Day 76+: weak topics first, then a rolling window over everything studied (multi-pass)."""
    kind = day_kind(day)
    row = dict(day=day, kind=kind, block=block_of(day), items=[], note="")
    if kind != "revision":
        row["note"] = "Mock exam over the last 25 days" if kind == "exam" else "Sunday 6-DPP pack"
        return row
    studied = state.all_studied_chapters()
    n = len(studied)
    idx = (day - config.SPRINT_DAYS - 1) * per_day
    row["revision_pass"] = (idx // n) + 2 if n else 2
    window = [studied[(idx + i) % n] for i in range(min(per_day, n))] if n else []
    row["items"] = [dict(subject=c["subject"], subject_family=c["subject_family"], class_level=c["class_level"],
                         source_file=c["source_file"], chapter=c["chapter"], pages="", n_chunks=0) for c in window]
    row["weak_topics"] = state.revision_priority()[:3] or state.weak_topics(3)
    row["pyq_families"] = list(dict.fromkeys(i["subject_family"] for i in row["items"]))
    row["mains_papers"] = sorted({p for f in row["pyq_families"] for p in config.MAINS_PAPERS_FOR.get(f, [1])})
    row["note"] = "Revision: re-read notes, redo wrong PYQs, write 2 Mains answers."
    return row


def describe(row: dict) -> str:
    kind = row["kind"].upper()
    lines = [f"Day {row['day']}  |  Block {row.get('block', '?')}  |  {kind}"]
    for i in row.get("items", []):
        lines.append(f"   - {i['subject']} (Class {i['class_level']}): {i['chapter']}  [{i['source_file']} pp.{i.get('pages', '')}]")
    for w in row.get("weak_topics", []) or []:
        lines.append(f"   ! weak: {w.get('subject')} / {w.get('topic')}")
    if row.get("pyq_families"):
        lines.append(f"   PYQ families: {', '.join(row['pyq_families'])}  |  Mains papers: GS-{', GS-'.join(map(str, row.get('mains_papers', [])))}")
    if row.get("note"):
        lines.append(f"   {row['note']}")
    return "\n".join(lines)


def coverage_report(state: StateManager, db: ChunkDB | None = None) -> str:
    db = db or ChunkDB()
    all_ch = {(c["source_file"], c["chapter"]) for c in db.list_chapters()}
    done = {(c["source_file"], c["chapter"]) for c in state.all_studied_chapters()}
    pq = {dt: len(db.select({"doc_type": dt})) for dt in ("prelims_pyq", "mains_pyq")}
    sv = {"prelims_pyq": len(state.served_ids("prelims")), "mains_pyq": len(state.served_ids("mains"))}
    day = state.get_day()
    exp = sum(1 for d in range(1, min(day, config.SPRINT_DAYS + 1)) if day_kind(d) == "study")
    tot_study = sum(1 for d in range(1, config.SPRINT_DAYS + 1) if day_kind(d) == "study")
    return (f"Day {day} ({state.mode()})\n"
            f"NCERT chapters covered: {len(done & all_ch)}/{len(all_ch)}  "
            f"(study days elapsed: {exp}/{tot_study})\n"
            f"Prelims PYQ items seen: {sv['prelims_pyq']}/{pq['prelims_pyq']}\n"
            f"Mains PYQ items seen:   {sv['mains_pyq']}/{pq['mains_pyq']}")
