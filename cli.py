"""
cli.py - command line front-end for every stage.   python cli.py --help   |   python cli.py menu
"""
from __future__ import annotations

import argparse
import sys
import textwrap
from pathlib import Path

import config
import planner
from state_manager import StateManager

_engine = None


def eng():
    """Lazy-create the engine (loads embedding model only when needed)."""
    global _engine
    if _engine is None:
        from study_engine import StudyEngine
        _engine = StudyEngine()
    return _engine


def hr(title=""):
    print("\n" + "=" * 8 + f" {title} " + "=" * max(4, 70 - len(title)))


def read_answer(args) -> str:
    if getattr(args, "file", None):
        return Path(args.file).read_text(encoding="utf-8-sig")
    if getattr(args, "text", None):
        return args.text
    print("Paste your answer; finish with a line containing only END:")
    lines = []
    for ln in sys.stdin:
        if ln.strip() == "END":
            break
        lines.append(ln)
    return "".join(lines)


# ----------------------------------------------------------------------------- commands
def cmd_status(a):
    st = StateManager()
    print(planner.coverage_report(st))
    hr("Today")
    print(planner.describe(planner.plan_for_day(st, st.get_day())))
    weak = st.weak_topics(5)
    if weak:
        hr("Weakest topics (open mistakes)")
        for w in weak:
            print(f"  {w['subject']} / {w['topic']}: {w['n']} open  ({w['dominant_error']})")


def cmd_plan(a):
    st = StateManager()
    if a.rebuild or not st.plan_exists():
        planner.build_plan(st)
        print("Plan (re)built from the ingested corpus.")
    days = range(1, config.SPRINT_DAYS + 1) if a.all else [a.day or st.get_day()]
    for d in days:
        print(planner.describe(planner.plan_for_day(st, d)), "\n")


def cmd_chapters(a):
    from retriever import HybridRetriever
    r = HybridRetriever()
    fam = config.canonical_subject(a.subject)[1] if a.subject else None
    for i, c in enumerate(r.db.list_chapters(None if fam in (None, "Unknown") else fam, None, a.cls), 1):
        print(f"{i:>3}. [{c['subject']} · Class {c['class_level']}] {c['chapter']}  ({c['source_file']} pp.{c['ps']}-{c['pe']})")


def cmd_set_day(a):
    StateManager().set_day(a.n)
    print(f"Day set to {a.n}")


def cmd_start(a):
    import datetime as dt
    d = config.today() + dt.timedelta(days=1 if a.tomorrow else 0)
    StateManager().start_sprint(d)
    print(f"Sprint starts {d}: Day 1 is {d}. The 5 AM job and the app follow the calendar from here.")


def cmd_advance(a):
    print(f"Now on Day {StateManager().advance_day()}")


def cmd_notes(a):
    print(eng().notes(a.subject, a.cls, a.chapter, day=a.day))


def _pyq_session(a, topic, family, day):
    e = eng()
    qs = e.prelims_questions(topic, family, n=a.n)
    if not qs:
        print("No parseable Prelims PYQs matched.")
        return
    e.mark_pyq_served(qs, day)
    for i, q in enumerate(qs, 1):
        hr(f"PYQ {i}/{len(qs)}")
        print(q.render(number=i))
        if a.solutions:
            print(e.explain_pyq(q))
            continue
        ans = input("Your answer (a/b/c/d, Enter=skip, q=quit): ").strip().lower()
        if ans == "q":
            break
        tag = None
        if ans in list("abcd") and q.answer and ans != q.answer:
            tag = ask_tag()
        if ans in list("abcd"):
            e.record_pyq_answer(q, ans, day, tag)
        print(("✔ Correct. " if ans == q.answer else "✘ Wrong. ") + (f"Key: ({q.answer})" if q.answer else ""))
        print(e.explain_pyq(q))


def ask_tag() -> str:
    m = {"c": "concept_gap", "m": "misread_question", "f": "factual_trap", "g": "guess_error"}
    x = input("Why wrong? [c]oncept gap / [m]isread / [f]actual trap / [g]uess (Enter=c): ").strip().lower()
    return m.get(x[:1], "concept_gap")


def cmd_pyq(a):
    fam = config.canonical_subject(a.subject)[1] if a.subject else None
    _pyq_session(a, a.topic, None if fam == "Unknown" else fam, a.day or StateManager().get_day())


def cmd_mains(a):
    e = eng()
    day = a.day or e.state.get_day()
    fam = config.canonical_subject(a.subject)[1] if a.subject else None
    fam = None if fam == "Unknown" else fam
    qs = e.mains_questions(a.topic, fam, n=a.n)
    e.mark_mains_served(qs, day)
    if not qs:
        print("No Mains questions matched.")
    for i, q in enumerate(qs, 1):
        hr(f"Mains Q{i}  (GS-{q.gs_paper} · {q.source_file} p.{q.page} · id {q.chunk_id})")
        print(textwrap.fill(q.text, 100))
        print()
        print(e_breakdown(q))
        if a.reveal or input("\nPress Enter to reveal the answer skeleton (or 's' to skip): ").lower() != "s":
            print(e.mains_skeleton(q, fam))
    print("\nSubmit your answer:  python cli.py submit --kind mains --ref <id> --file answer.txt")


def e_breakdown(q):
    from study_engine import directive_breakdown
    return directive_breakdown(q.text)


def cmd_dpp(a):
    e = eng()
    day = a.day or e.state.get_day()
    if a.show:
        row = e.state.get_dpp(pack_day=day, sheet_no=a.show)
        print(row["sheet_md"] if row else "Sheet not generated yet.")
        if row and a.key:
            print("\n" + row["key_md"])
        return
    if planner.day_kind(day) != "dpp" and not a.force:
        print(f"Day {day} is not a DPP day (every {config.DPP_EVERY}th). Use --force to generate anyway.")
        return
    sheets = e.build_dpp_pack(day)
    for s in sheets:
        print(f"DPP-{s['sheet_no']}  (study day {s['study_day']}, id {s['id']}): " +
              "; ".join(t["chapter"] for t in s["topics"])[:90])
    print(f"\nSaved under {config.EXPORT_DIR / 'dpp'}.  View: python cli.py dpp --day {day} --show 1")


def cmd_submit(a):
    e = eng()
    answer = read_answer(a)
    if a.kind == "dpp":
        row = e.state.get_dpp(dpp_id=a.id) if a.id else e.state.get_dpp(pack_day=a.day, sheet_no=a.sheet)
        if not row:
            print("DPP sheet not found (use --id N or --day D --sheet 1-6).")
            return
        fb = e.grade("dpp", row["sheet_md"], answer, ref=str(row["id"]),
                     topic_hint=", ".join(t["chapter"] for t in __import__("json").loads(row["topics"])),
                     dpp_id=row["id"], key_md=row["key_md"])
    else:
        q = a.question
        if a.ref and not q:
            from retriever import ChunkDB
            hit = ChunkDB().get([a.ref]).get(a.ref)
            q = hit.text if hit else None
        if not q:
            print("Give --ref <mains question id> or --question \"...\"")
            return
        fb = e.grade("mains", q, answer, ref=a.ref or "adhoc", topic_hint=a.topic or "")
    print(fb)


def cmd_exam(a):
    e = eng()
    st = e.state
    day = a.day or st.get_day()
    if a.report:
        print(e.exam_report(a.report))
        return
    if a.score or a.answers:
        eid = a.id or (st.get_exam(day=day) or {}).get("id")
        ex = st.get_exam(eid) if eid else None
        if not ex:
            print("No exam found - generate one first.")
            return
        answers, tags = {}, {}
        if a.answers:   # file format: "1:a 2:c 3:- ..." whitespace/comma/newline separated
            for tok in Path(a.answers).read_text(encoding="utf-8-sig").replace(",", " ").split():
                if ":" in tok:
                    n, v = tok.split(":", 1)
                    if n.isdigit() and v.lower() in list("abcd"):
                        answers[int(n)] = v.lower()
        else:
            for i, m in enumerate(ex["content"]["mcqs"], 1):
                hr(f"Q{i}/{len(ex['content']['mcqs'])}")
                print(m["stem"] + "\n" + "\n".join(f"   ({k}) {v}" for k, v in m["options"].items()))
                v = input("Answer (a-d, Enter=skip, q=finish): ").strip().lower()
                if v == "q":
                    break
                if v in list("abcd"):
                    answers[i] = v
            for i, v in answers.items():           # tag mistakes once all answers are in
                m = ex["content"]["mcqs"][i - 1]
                if v != m["answer"]:
                    print(f"\nQ{i} wrong (key {m['answer']}): {m['stem'][:90]}...")
                    tags[i] = ask_tag()
        print(e.score_exam(ex["id"], answers, tags))
        return
    if planner.day_kind(day) != "exam" and not a.force:
        print(f"Day {day} is not an exam day ({config.EXAM_DAYS}). Use --force to generate anyway.")
        return
    ex = e.generate_exam(day)
    print(f"Exam #{ex['id']} generated: {len(ex['mcqs'])} MCQs + {len(ex['mains'])} analytical questions.")
    print(f"Paper/key: {config.EXPORT_DIR / 'exams'}")
    print(f"Take it:   python cli.py exam --id {ex['id']} --score      (or --answers answers.txt)")


def cmd_mistakes(a):
    for m in StateManager().mistakes(unresolved_only=not a.all, limit=a.limit):
        print(f"[{m['error_tag']}] day {m['day']} {m['subject']} / {m['topic']}  (q {m['qid']})" + (" ✓resolved" if m["resolved"] else ""))


def cmd_export(a):
    print("Exported:", StateManager().export_json())


def cmd_runday(a):
    """Guided Day flow: notes -> PYQ drill -> 2 Mains (study days); DPP/exam on those days."""
    st = StateManager()
    day = st.get_day()
    plan = planner.plan_for_day(st, day)
    hr(f"DAY {day}")
    print(planner.describe(plan))
    if plan["kind"] == "dpp":
        a.force, a.show, a.key = False, None, False
        return cmd_dpp(a)
    if plan["kind"] == "exam":
        a.force, a.score, a.answers, a.report, a.id = False, False, None, None, None
        return cmd_exam(a)
    e = eng()
    for it in plan.get("items", []):
        if not a.skip_notes:
            hr(f"Stage 1 - Notes: {it['chapter']}")
            print(e.notes(it["subject"], it["class_level"], it["chapter"], day=day))
    topic = " ".join(i["chapter"] for i in plan.get("items", [])) or " ".join(plan.get("pyq_families", []))
    fam = (plan.get("pyq_families") or [None])[0]
    hr("Stage 2 - Prelims PYQ drill")
    a.n, a.solutions = a.pyqs, a.solutions
    _pyq_session(a, topic, fam, day)
    hr("Stage 3 - Mains questions")
    qs = e.mains_questions(topic, fam, n=2, papers=plan.get("mains_papers"))
    e.mark_mains_served(qs, day)
    for i, q in enumerate(qs, 1):
        print(f"\nMains Q{i} (GS-{q.gs_paper}, id {q.chunk_id}): {q.text}\n{e_breakdown(q)}")
        if input("\nEnter = reveal skeleton, s = skip: ").lower() != "s":
            print(e.mains_skeleton(q, fam))
    print("\nDay complete. Run `python cli.py advance` to move to the next day.")


def cmd_menu(a):
    items = [("Today's plan / status", lambda: cmd_status(a)),
             ("Run today's guided flow", lambda: cmd_runday(argparse.Namespace(skip_notes=False, pyqs=8, solutions=False, day=None))),
             ("Stage 1: chapter notes", lambda: cmd_notes(argparse.Namespace(subject=input("Subject: "), cls=int(input("Class: ") or 0) or None, chapter=input("Chapter name or #: "), day=None))),
             ("Stage 2: Prelims PYQ drill", lambda: cmd_pyq(argparse.Namespace(topic=input("Topic: "), subject=input("Subject: ") or None, n=10, solutions=False, day=None))),
             ("Stage 3: Mains questions", lambda: cmd_mains(argparse.Namespace(topic=input("Topic: "), subject=input("Subject: ") or None, n=2, reveal=False, day=None))),
             ("Stage 4: generate DPP pack", lambda: cmd_dpp(argparse.Namespace(day=None, show=None, key=False, force=True))),
             ("Stage 5: submit answer (mains)", lambda: cmd_submit(argparse.Namespace(kind="mains", ref=input("Mains question id: "), question=None, topic="", file=input("Answer file (blank=paste): ") or None, text=None, id=None, day=None, sheet=None))),
             ("Stage 6: monthly exam", lambda: cmd_exam(argparse.Namespace(day=None, id=None, score=False, answers=None, report=None, force=True))),
             ("Advance to next day", lambda: cmd_advance(a)),
             ("Mistake log", lambda: cmd_mistakes(argparse.Namespace(all=False, limit=30))),
             ("Export state JSON", lambda: cmd_export(a))]
    while True:
        hr("UPSC 75-Day RAG Study System")
        for i, (name, _) in enumerate(items, 1):
            print(f" {i:>2}. {name}")
        print("  0. Quit")
        c = input("> ").strip()
        if c in ("0", "q", ""):
            return
        if c.isdigit() and 1 <= int(c) <= len(items):
            try:
                items[int(c) - 1][1]()
            except KeyboardInterrupt:
                print("\n(cancelled)")
            except Exception as ex:
                print(f"Error: {type(ex).__name__}: {ex}")


# ----------------------------------------------------------------------------- parser
def build_parser():
    p = argparse.ArgumentParser(prog="cli.py", description="UPSC CSE + CAPF 75-day RAG study system")
    sp = p.add_subparsers(dest="cmd", required=True)

    def add(name, fn, help_):
        s = sp.add_parser(name, help=help_)
        s.set_defaults(fn=fn)
        return s

    add("status", cmd_status, "day, coverage, weak topics")
    s = add("plan", cmd_plan, "show/rebuild the 75-day plan"); s.add_argument("--day", type=int); s.add_argument("--all", action="store_true"); s.add_argument("--rebuild", action="store_true")
    s = add("chapters", cmd_chapters, "list indexed NCERT chapters"); s.add_argument("--subject"); s.add_argument("--class", dest="cls", type=int)
    s = add("set-day", cmd_set_day, "jump to a day"); s.add_argument("n", type=int)
    add("advance", cmd_advance, "go to next day")
    s = add("start-sprint", cmd_start, "anchor Day 1 to today (or tomorrow)"); s.add_argument("--tomorrow", action="store_true")
    s = add("notes", cmd_notes, "Stage 1 chapter notes"); s.add_argument("--subject", required=True); s.add_argument("--class", dest="cls", type=int); s.add_argument("--chapter", required=True, help="name fragment or list index"); s.add_argument("--day", type=int)
    s = add("pyq", cmd_pyq, "Stage 2 Prelims drill"); s.add_argument("--topic", required=True); s.add_argument("--subject"); s.add_argument("-n", type=int, default=10); s.add_argument("--solutions", action="store_true", help="show solutions immediately"); s.add_argument("--day", type=int)
    s = add("mains", cmd_mains, "Stage 3 Mains questions"); s.add_argument("--topic", required=True); s.add_argument("--subject"); s.add_argument("-n", type=int, default=2); s.add_argument("--reveal", action="store_true"); s.add_argument("--day", type=int)
    s = add("dpp", cmd_dpp, "Stage 4 DPP pack"); s.add_argument("--day", type=int); s.add_argument("--show", type=int, help="print sheet N"); s.add_argument("--key", action="store_true"); s.add_argument("--force", action="store_true")
    s = add("submit", cmd_submit, "Stage 5 grade an answer"); s.add_argument("--kind", choices=["dpp", "mains"], required=True); s.add_argument("--id", type=int, help="dpp id"); s.add_argument("--day", type=int, help="dpp pack day"); s.add_argument("--sheet", type=int); s.add_argument("--ref", help="mains question id"); s.add_argument("--question"); s.add_argument("--topic"); s.add_argument("--file"); s.add_argument("--text")
    s = add("exam", cmd_exam, "Stage 6 monthly exam"); s.add_argument("--day", type=int); s.add_argument("--id", type=int); s.add_argument("--score", action="store_true", help="take/score MCQs interactively"); s.add_argument("--answers", help="file like '1:a 2:c ...'"); s.add_argument("--report", type=int, help="print report for exam id"); s.add_argument("--force", action="store_true")
    s = add("mistakes", cmd_mistakes, "mistake log"); s.add_argument("--all", action="store_true"); s.add_argument("--limit", type=int, default=50)
    add("export", cmd_export, "export state to JSON")
    s = add("run-day", cmd_runday, "guided flow for the current day"); s.add_argument("--skip-notes", action="store_true"); s.add_argument("--pyqs", type=int, default=8); s.add_argument("--solutions", action="store_true"); s.add_argument("--day", type=int)
    add("menu", cmd_menu, "interactive menu")
    return p


def main(argv=None):
    a = build_parser().parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
