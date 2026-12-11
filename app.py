"""Lightweight Streamlit UI:  streamlit run app.py"""
import streamlit as st
import config, planner
from state_manager import StateManager
from study_engine import StudyEngine, directive_breakdown

st.set_page_config(page_title="UPSC 75-Day RAG", layout="wide")


@st.cache_resource
def get_engine():
    return StudyEngine()


e = get_engine()
state = e.state
day = state.get_day()
plan = planner.plan_for_day(state, day)

with st.sidebar:
    st.title("UPSC CSE + CAPF")
    st.metric("Day", f"{day} ({state.mode()})")
    st.code(planner.describe(plan))
    if st.button("Advance to next day"):
        state.advance_day(); st.rerun()
    n = st.number_input("Jump to day", 1, 400, day)
    if st.button("Set day"):
        state.set_day(int(n)); st.rerun()
    st.text(planner.coverage_report(state, e.ret.db))

tabs = st.tabs(["1 Notes", "2 Prelims drill", "3 Mains", "4 DPP", "5 Submit", "6 Exam", "Mistakes"])

with tabs[0]:
    items = plan.get("items", [])
    if items:
        choice = st.selectbox("Today's chapters", range(len(items)), format_func=lambda i: items[i]["chapter"])
        if st.button("Generate notes"):
            it = items[choice]
            with st.spinner("Retrieving + writing notes..."):
                st.markdown(e.notes(it["subject"], it["class_level"], it["chapter"], day=day))
    subj = st.text_input("...or any subject"); cls = st.number_input("Class", 0, 12, 0); chap = st.text_input("Chapter name/#")
    if st.button("Notes for chapter") and subj and chap:
        st.markdown(e.notes(subj, cls or None, chap, day=day))

with tabs[1]:
    topic = st.text_input("Topic", " ".join(i["chapter"] for i in items)[:200] if items else "")
    fam = st.selectbox("Family", [None] + list(config.RELATED_FAMILIES))
    if st.button("Fetch PYQs"):
        st.session_state.qs = e.prelims_questions(topic, fam, 8)
        e.mark_pyq_served(st.session_state.qs, day)
    for i, q in enumerate(st.session_state.get("qs", []), 1):
        st.markdown(q.render(number=i))
        ans = st.radio("Your answer", ["-", "a", "b", "c", "d"], key=f"a{i}", horizontal=True)
        if st.button("Check", key=f"c{i}"):
            if ans != "-":
                e.record_pyq_answer(q, ans, day)
            st.markdown(e.explain_pyq(q))

with tabs[2]:
    mtopic = st.text_input("Mains topic", topic if items else "")
    if st.button("Get 2 Mains questions"):
        st.session_state.mq = e.mains_questions(mtopic, None, 2, papers=plan.get("mains_papers"))
        e.mark_mains_served(st.session_state.mq, day)
    for q in st.session_state.get("mq", []):
        st.info(f"GS-{q.gs_paper} · id {q.chunk_id}\n\n{q.text}")
        st.markdown(directive_breakdown(q.text))
        with st.expander("Answer skeleton (try first!)"):
            if st.button("Reveal", key="sk" + q.chunk_id):
                st.markdown(e.mains_skeleton(q))

with tabs[3]:
    if st.button("Generate DPP pack for this day"):
        with st.spinner("Building 6 sheets..."):
            e.build_dpp_pack(day)
    for r in state.list_dpps():
        st.write(f"DPP id {r['id']} · day {r['pack_day']} · sheet {r['sheet_no']} · score {r['score']}")
    sid = st.number_input("Show DPP id", 0, 9999, 0)
    if sid and (row := state.get_dpp(dpp_id=int(sid))):
        st.markdown(row["sheet_md"])
        if st.checkbox("Show key"):
            st.markdown(row["key_md"])

with tabs[4]:
    kind = st.radio("Kind", ["mains", "dpp"], horizontal=True)
    ref = st.text_input("Mains question id / DPP id")
    ans = st.text_area("Your answer", height=250)
    up = st.file_uploader("...or upload .txt/.md", type=["txt", "md"])
    if up:
        ans = up.read().decode("utf-8", "ignore")
    if st.button("Grade") and ans and ref:
        if kind == "dpp":
            row = state.get_dpp(dpp_id=int(ref))
            fb = e.grade("dpp", row["sheet_md"], ans, ref=ref, dpp_id=row["id"], key_md=row["key_md"])
        else:
            hit = e.ret.db.get([ref]).get(ref)
            fb = e.grade("mains", hit.text if hit else ref, ans, ref=ref)
        st.markdown(fb)

with tabs[5]:
    if st.button("Generate exam for current day"):
        ex = e.generate_exam(day)
        st.success(f"Exam #{ex['id']} created; files in data/exports/exams")
    for r in state.list_exams():
        st.write(r)
    eid = st.number_input("Exam id", 0, 999, 0)
    if eid and (ex := state.get_exam(int(eid))):
        answers = {}
        for i, m in enumerate(ex["content"]["mcqs"], 1):
            st.markdown(f"**Q{i}.** {m['stem']}")
            answers[i] = st.radio("", ["-", *m["options"]], key=f"e{i}", horizontal=True,
                                  format_func=lambda k, m=m: k if k == "-" else f"({k}) {m['options'][k]}")
        if st.button("Score exam"):
            st.markdown(e.score_exam(int(eid), {i: a for i, a in answers.items() if a != "-"}))

with tabs[6]:
    st.dataframe(state.mistakes(False, 200))
    st.dataframe(state.weak_topics(20))
