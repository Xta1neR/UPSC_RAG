"""
daily.py - builds the "daily packet" (schedule + notes + MCQs + Mains Qs, or DPP pack / exam)
that the 5 AM job pre-generates and the mobile app displays.
"""
from __future__ import annotations

import datetime as dt
import math
from pathlib import Path

import config
import planner
from state_manager import StateManager
from study_engine import StudyEngine, PYQ, directive_breakdown, parse_pyq


# ----------------------------------------------------------------------------- calendar
def calendar_day(st: StateManager, today: dt.date | None = None) -> int:
    start = dt.date.fromisoformat(st.get_meta("start_date"))
    return ((today or config.today()) - start).days + 1


def sync_day(st: StateManager) -> int:
    """Make the stored day follow the calendar. Returns 0 if the sprint has not started yet."""
    d = calendar_day(st)
    if d < 1:
        return 0
    if d != st.get_day():
        st.set_day(d)
    return d


# ----------------------------------------------------------------------------- helpers
def _fam_of(subject: str) -> str | None:
    f = config.FAMILY_OF.get(subject) or config.canonical_subject(subject)[1]
    return None if f == "Unknown" else f


def mcq_dict(q: PYQ) -> dict:
    return dict(id=q.chunk_id, stem=q.stem, options=q.options, answer=q.answer, topic=q.topic, subject=q.subject,
                source_file=q.source_file, page=q.page, year=q.year, source_explanation=q.explanation[:700])


def gather_mcqs(e: StudyEngine, plan: dict, n: int, day: int) -> list[dict]:
    """~1/3 from weak topics (if any), the rest topic-matched to today's chapters. Prefers keyed questions."""
    st = e.state
    topic = " ".join(i["chapter"] for i in plan.get("items", [])) or " ".join(plan.get("pyq_families", [])) or "general studies"
    fams = plan.get("pyq_families") or [None]
    chs = [(i["source_file"], i["chapter"]) for i in plan.get("items", []) if i.get("source_file")]
    picked: list[PYQ] = []
    seen: set[str] = set()

    def add(qs):
        for q in qs:
            if q.chunk_id not in seen and len(picked) < n:
                seen.add(q.chunk_id)
                picked.append(q)

    weak = st.weak_topics(3)
    n_weak = n // 3 if weak else 0
    for w in weak:
        if len(picked) >= n_weak:
            break
        qs = [q for q in e.prelims_questions(f"{w['subject']} {w['topic']}", _fam_of(w["subject"]), n=6) if q.answer]
        add(qs[:max(1, n_weak // len(weak))])
    if chs:                                                  # 1) PYQs matched to today's chapters at index time
        add([q for q in e.prelims_questions(topic, fams[0], n=n * 2, chapters=chs) if q.answer][:n])
    for fam in fams:                                         # 2) semantic top-up
        per = max(3, math.ceil((n - len(picked)) / len(fams)))
        add([q for q in e.prelims_questions(topic, fam, n=per * 2) if q.answer][:per])
    if len(picked) < n:                                    # pad (keyless questions are allowed as a last resort)
        add(e.prelims_questions(topic, None, n=n * 2))
    e.mark_pyq_served(picked, day)
    return [mcq_dict(q) for q in picked]


def _week_plan(st: StateManager, day: int) -> dict:
    rows = [r for r in st.studied_range(max(1, day - 8), day) if r["stage"] == "notes"]
    return dict(items=[dict(chapter=r["chapter"], subject=r["subject"]) for r in rows],
                pyq_families=list(dict.fromkeys(r["subject_family"] for r in rows)))


# ----------------------------------------------------------------------------- packet
def generate_packet(e: StudyEngine, day: int, force: bool = False) -> dict:
    st = e.state
    if not force:
        existing = st.get_packet(day)
        if existing:
            return existing
    plan = planner.plan_for_day(st, day)
    kind = plan["kind"]
    pk = dict(day=day, kind=kind, date=config.today().isoformat(), plan=plan, summary="", notes=[], mcqs=[], mains=[],
              dpp=[], exam=None, errors=[], mode="sprint" if day <= config.SPRINT_DAYS else "revision")

    # ---- Stage 1: notes (revision days re-use the first-pass notes)
    if kind in ("study", "pyq_focus", "revision"):
        for it in plan.get("items", []):
            try:
                md = None
                if kind == "revision":
                    p = st.notes_path_for(it["source_file"], it["chapter"])
                    if p and Path(p).exists():
                        md = Path(p).read_text(encoding="utf-8")
                if md is None:
                    md = e.notes(it["subject"], it["class_level"], it["chapter"], day=day,
                                 orig_chapter=it.get("orig_chapter"), page_start=it.get("page_start"),
                                 page_end=it.get("page_end"), source_file=it.get("source_file"))
                pk["notes"].append(dict(chapter=it["chapter"], orig_chapter=it.get("orig_chapter", it["chapter"]),
                                        subject=it["subject"], class_level=it["class_level"],
                                        source_file=it.get("source_file", ""), pages=it.get("pages", ""),
                                        page_start=it.get("page_start"), page_end=it.get("page_end"), md=md))
            except Exception as ex:
                pk["errors"].append(f"notes: {it['chapter']}: {ex}")

    # ---- Stage 2: MCQs
    try:
        if kind in ("study", "pyq_focus", "revision"):
            pk["mcqs"] = gather_mcqs(e, plan, config.DAILY_MCQS, day)
        elif kind == "dpp":
            pk["mcqs"] = gather_mcqs(e, _week_plan(st, day), 10, day)
    except Exception as ex:
        pk["errors"].append(f"mcqs: {ex}")

    # ---- Stage 3: 1 daily Mains writing question (not on exam days)
    try:
        if kind != "exam":
            base = plan if plan.get("items") else _week_plan(st, day)
            topic = " ".join(i["chapter"] for i in base.get("items", [])) or "governance society economy security"
            fam = (base.get("pyq_families") or [None])[0]
            chs = [(i["source_file"], i["chapter"]) for i in base.get("items", []) if i.get("source_file")]
            qs = e.mains_questions(topic, fam, n=config.DAILY_MAINS, papers=plan.get("mains_papers"), chapters=chs)
            e.mark_mains_served(qs, day)
            pk["mains"] = [dict(id=q.chunk_id, text=q.text, gs_paper=q.gs_paper, source_file=q.source_file,
                                page=q.page, year=q.year, directive_md=directive_breakdown(q.text), family=fam)
                           for q in qs]
    except Exception as ex:
        pk["errors"].append(f"mains: {ex}")

    # ---- Stage 4 / 6
    try:
        if kind == "dpp":
            pk["dpp"] = [dict(id=s["id"], sheet_no=s["sheet_no"], study_day=s["study_day"],
                              title="; ".join(t["chapter"] for t in s["topics"])[:110]) for s in e.build_dpp_pack(day)]
        elif kind == "exam":
            ex = e.generate_exam(day)
            pk["exam"] = dict(id=ex["id"], n_mcq=len(ex["mcqs"]), n_mains=len(ex["mains"]))
    except Exception as ex:
        pk["errors"].append(f"{kind}: {ex}")

    # ---- Daily Summary (covers chapters, PYQs, and Mains question for the day)
    try:
        pk["summary"] = e.daily_summary(day, plan, len(pk["mcqs"]), len(pk["mains"]))
    except Exception as ex:
        pk["errors"].append(f"summary: {ex}")

    st.save_packet(day, pk)
    st.log_event("packet_generated", day=day, kind=kind, errors=len(pk["errors"]))
    return pk


def notify(day: int, pk: dict):
    """Optional phone push through ntfy.sh (set UPSC_NTFY_TOPIC)."""
    if not config.NTFY_TOPIC:
        return
    import requests
    plan = pk["plan"]
    kind = {"study": "Study", "dpp": "Sunday DPP", "exam": "EXAM DAY", "revision": "Revision",
            "pyq_focus": "PYQ focus"}.get(pk["kind"], pk["kind"])
    chapters = ", ".join(i["chapter"] for i in plan.get("items", [])[:3]) or plan.get("note", "")
    body = f"{chapters}\n{len(pk['mcqs'])} MCQs, {len(pk['mains'])} Mains Qs ready."
    if pk["errors"]:
        body += f"\n({len(pk['errors'])} warnings - open app)"
    headers = {"Title": f"Day {day} - {kind}", "Tags": "books"}
    if config.PUBLIC_URL:
        headers["Click"] = config.PUBLIC_URL
    try:
        requests.post(f"https://ntfy.sh/{config.NTFY_TOPIC}", data=body.encode("utf-8"), timeout=15, headers=headers)
    except Exception as e:
        print("notify failed:", e)
