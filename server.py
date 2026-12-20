"""
server.py - FastAPI backend + static PWA for the mobile study app.
    python server.py          then open  http://<your-PC-ip>:8000  on your phone
"""
from __future__ import annotations

import hashlib
import hmac
import os
import re
import socket
import sqlite3
import threading
import time
import zipfile

from contextlib import asynccontextmanager
from fastapi import APIRouter, Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

import config
import daily
import planner
from study_engine import parse_mains, parse_pyq


@asynccontextmanager
async def lifespan(_app: FastAPI):
    if config.CLOUD and not config.APP_PIN:
        raise RuntimeError("UPSC_PIN (your passphrase) must be set for a cloud deployment.")
    threading.Thread(target=scheduler_loop, daemon=True).start()
    yield


app = FastAPI(title="UPSC 75-Day Study App", lifespan=lifespan)
STATIC = config.STATIC_DIR

# ----------------------------------------------------------------------------- engine singleton
_engine = None
_elock = threading.Lock()


def eng():
    global _engine
    with _elock:
        if _engine is None:
            from study_engine import StudyEngine
            _engine = StudyEngine()
    return _engine


# ----------------------------------------------------------------------------- background generation
_gen: dict[int, dict] = {}
_glock = threading.Lock()
_gen_serial = threading.Lock()       # one packet at a time (LLM rate limits, RAM)


def start_generation(day: int, force: bool = False, notify: bool = False):
    with _glock:
        s = _gen.get(day)
        if s and s["state"] == "running":
            return
        _gen[day] = dict(state="running", t=time.time())

    def run():
        try:
            with _gen_serial:
                pk = daily.generate_packet(eng(), day, force=force)
            _gen.pop(day, None)
            if notify:
                daily.notify(day, pk)
        except Exception as ex:                      # surfaced to the app with a Retry button
            _gen[day] = dict(state="error", msg=f"{type(ex).__name__}: {ex}")

    threading.Thread(target=run, daemon=True).start()


# ----------------------------------------------------------------------------- auth
# Passphrase -> /api/login -> signed 45-day token. Failed logins are rate-limited per client IP.
_SECRET = hashlib.sha256((config.APP_PIN + "|upsc-session-v1").encode()).digest()
_fails: dict[str, list[float]] = {}
_all_fails: list[float] = []
_fail_lock = threading.Lock()


def _sig(exp: int) -> str:
    return hmac.new(_SECRET, str(exp).encode(), hashlib.sha256).hexdigest()


def make_token(days: int = 45) -> str:
    exp = int(time.time()) + days * 86400
    return f"{exp}.{_sig(exp)}"


def token_ok(t: str) -> bool:
    try:
        exp, sig = t.split(".")
        return int(exp) > time.time() and hmac.compare_digest(sig, _sig(int(exp)))
    except Exception:
        return False


def auth(x_token: str = Header(default="")):
    if config.APP_PIN and not token_ok(x_token):
        raise HTTPException(status_code=401, detail="login required")


def client_ip(req: Request) -> str:
    if os.getenv("FLY_APP_NAME"):
        fip = req.headers.get("fly-client-ip")
        if fip:
            return fip
    return req.client.host if req.client else "?"


_llm_hits: dict[str, list[float]] = {}
_llm_lock = threading.Lock()


def _prune_window(store: dict[str, list[float]], cutoff: float, max_keys: int = 512) -> None:
    if len(store) <= max_keys:
        return
    stale = [k for k, ts in store.items() if not any(t >= cutoff for t in ts)]
    for k in stale:
        store.pop(k, None)


def llm_rate_limit(req: Request, max_per_min: int = 20) -> None:
    ip, now = client_ip(req), time.time()
    cutoff = now - 60.0
    with _llm_lock:
        _prune_window(_llm_hits, cutoff)
        recent = [t for t in _llm_hits.get(ip, []) if t >= cutoff]
        if len(recent) >= max_per_min:
            _llm_hits[ip] = recent
            raise HTTPException(429, "Rate limit exceeded for AI requests. Please wait a minute.")
        recent.append(now)
        _llm_hits[ip] = recent


open_api = APIRouter(prefix="/api")
api = APIRouter(prefix="/api", dependencies=[Depends(auth)])


@open_api.get("/ping")
def ping(x_token: str = Header(default="")):
    return dict(pin_required=bool(config.APP_PIN), ok=(not config.APP_PIN) or token_ok(x_token))


@open_api.post("/login")
def login(body: dict, request: Request):
    ip, now = client_ip(request), time.time()
    with _fail_lock:
        _prune_window(_fails, now - 900.0)
        fl = [t for t in _fails.get(ip, []) if now - t < 900]
        if fl:
            _fails[ip] = fl
        else:
            _fails.pop(ip, None)
        _all_fails[:] = [t for t in _all_fails if now - t < 3600]
        if len(fl) >= 5 or len(_all_fails) >= 40:
            raise HTTPException(429, "Too many attempts. Try again in 15 minutes.")
        if not config.APP_PIN or hmac.compare_digest(str(body.get("pin", "")), config.APP_PIN):
            return dict(token=make_token())
        fl.append(now)
        _fails[ip] = fl
        _all_fails.append(now)
    time.sleep(1.0)
    raise HTTPException(401, "Wrong passphrase")


# ----------------------------------------------------------------------------- day payloads
def day_payload(day: int, current: int, retry: bool = False) -> dict:
    s = eng().state
    if day > current:
        return dict(status="future", day=day, plan=planner.plan_for_day(s, day))
    pk = s.get_packet(day)
    if pk is None:
        g = _gen.get(day)
        if g and g["state"] == "error" and not retry:
            return dict(status="error", day=day, msg=g["msg"])
        start_generation(day)
        return dict(status="generating", day=day)
    # Backfill summary if packet was generated before daily_summary existed
    if not pk.get("summary"):
        try:
            pk["summary"] = eng().daily_summary(day, pk.get("plan", {}), len(pk.get("mcqs", [])), len(pk.get("mains", [])))
            s.save_packet(day, pk)
        except Exception:
            pass
    read_set = [f"{sf}||{ch}" for sf, ch in s.read_chapters_set()]
    custom_notes = {}
    for it in pk.get("plan", {}).get("items", []):
        cn = s.get_custom_note(it.get("source_file", ""), it.get("chapter", ""))
        if cn is not None:
            custom_notes[f"{it.get('source_file', '')}||{it.get('chapter', '')}"] = cn
    return dict(status="ready", day=day, current=current, packet=pk, done=s.is_complete(day),
                attempts=s.attempts_for([m["id"] for m in pk["mcqs"]]), streak=s.streak(current),
                total_days=config.SPRINT_DAYS, read_chapters=read_set, custom_notes=custom_notes,
                llm_available=eng().llm.available)


@api.get("/today")
def today(retry: int = 0):
    e = eng()
    s = e.state
    if not s.get_meta("sprint_started"):
        return dict(status="setup", has_index=e.ret.db.count() > 0)
    day = daily.sync_day(s)
    if day < 1:
        return dict(status="not_started", starts=s.get_meta("start_date"))
    if planner._plan_is_stale(s):
        planner.build_plan(s, db=e.ret.db)
    return day_payload(day, day, bool(retry))


@api.get("/day/{n}")
def get_day(n: int, retry: int = 0):
    s = eng().state
    cur = max(daily.sync_day(s), 1)
    return day_payload(n, cur, bool(retry))


def _plan_title(it: dict) -> str:
    cl = it.get("class_level")
    subj = it.get("subject") or ""
    ch = re.sub(r"\bChapter\s+(\d)\b", lambda m: f"Chapter {int(m.group(1)):02d}", it.get("chapter") or "")
    prefix = f"Class {cl} - " if cl else ""
    return f"{prefix}{subj} - {ch}" if subj else f"{prefix}{ch}"


@api.get("/plan")
def plan():
    e = eng()
    s = e.state
    cur = max(daily.sync_day(s), 1)
    if planner._plan_is_stale(s):
        planner.build_plan(s, db=e.ret.db)
    done, have = s.completed_days(), s.packet_days()
    rows = []
    for d in range(1, config.SPRINT_DAYS + 1):
        p = s.get_plan_day(d) or {}
        titles = [_plan_title(i) for i in p.get("items", [])]
        rows.append(dict(day=d, kind=p.get("kind"), block=p.get("block"), titles=titles,
                         note=p.get("note", ""), done=d in done, ready=d in have, today=d == cur))
    return dict(current=cur, rows=rows, block_days=config.BLOCK_DAYS, exam_days=list(config.EXAM_DAYS))


@api.post("/start")
def start(body: dict):
    import datetime as dt
    e = eng()
    if e.ret.db.count() == 0:
        raise HTTPException(400, "Corpus index not uploaded yet")
    d = config.today() + dt.timedelta(days=1 if body.get("tomorrow") else 0)
    e.state.start_sprint(d)
    return dict(start=d.isoformat())


def _req_int(val, name: str) -> int:
    try:
        if val is None or isinstance(val, bool):
            raise ValueError
        return int(val)
    except (TypeError, ValueError):
        raise HTTPException(400, f"invalid {name}")


@api.post("/complete")
def complete(body: dict):
    day = _req_int(body.get("day"), "day")
    s = eng().state
    s.mark_complete(day, bool(body.get("done", True)))
    return dict(ok=True, streak=s.streak(day))


@api.post("/shift")
def shift(body: dict):
    """Fell behind? shift the whole schedule (delta=-1 repeats today's content tomorrow)."""
    delta = _req_int(body.get("delta", -1), "delta")
    s = eng().state
    new = max(1, daily.sync_day(s) + delta)
    s.set_day(new)
    return dict(day=new)


@api.post("/regenerate")
def regenerate(body: dict):
    day = _req_int(body.get("day"), "day")
    s = eng().state
    s.delete_packet(day)
    _gen.pop(day, None)
    start_generation(day, force=True)
    return dict(ok=True)


# ----------------------------------------------------------------------------- MCQs
class AnswerIn(BaseModel):
    qid: str
    answer: str
    day: int


def _load_pyq(qid: str):
    hit = eng().ret.db.get([qid]).get(qid)
    q = parse_pyq(hit) if hit else None
    if not q:
        raise HTTPException(404, "question not found")
    return q


@api.post("/answer")
def answer(b: AnswerIn):
    e = eng()
    q = _load_pyq(b.qid)
    aid = e.record_pyq_answer(q, b.answer, b.day, None, context="app")
    ok = (b.answer.lower() == q.answer) if q.answer else None
    return dict(correct=ok, answer=q.answer, attempt_id=aid, explanation=q.explanation)


@api.post("/tag")
def tag(body: dict):
    if body.get("tag") not in config.ERROR_TAGS:
        raise HTTPException(400, "bad tag")
    if int(body.get("attempt_id") or 0):
        eng().state.set_error_tag(int(body["attempt_id"]), body["tag"])
    return dict(ok=True)


def _is_valid_cached_md(md: str, kind: str) -> bool:
    t = (md or "").strip()
    if len(t) < 40 or t.startswith("⚠"):
        return False
    low = t.lower()
    if any(bad in low[:300] for bad in (
        "<think>", "here's a thinking process", "here is a thinking process", "thinking process:",
        "we need to produce", "we need to answer", "we need to respond", "we need to provide",
        "we need to explain", "we need to output", "we need to follow",
    )):
        return False
    if kind == "q":
        return "correct answer" in low
    if kind == "sk":
        return ("introduction" in low) or ("core dimensions" in low) or ("##" in t)
    return True


@api.post("/explain")
def explain(body: dict, request: Request):
    qid = str(body.get("qid") or "").strip()
    if not qid:
        raise HTTPException(400, "qid required")
    llm_rate_limit(request)
    e = eng()
    cached = e.state.get_explain("q:" + qid)
    if cached and _is_valid_cached_md(cached, "q"):
        return dict(md=cached)
    md = e.explain_pyq(_load_pyq(qid))
    if _is_valid_cached_md(md, "q"):
        e.state.put_explain("q:" + qid, md)
    return dict(md=md)


@api.post("/more_mcqs")
def more_mcqs(body: dict):
    day = _req_int(body.get("day"), "day")
    n = _req_int(body.get("n", 10), "n")
    e = eng()
    pk = e.state.get_packet(day) or {}
    plan = pk.get("plan", {})
    have = {m["id"] for m in pk.get("mcqs", [])}
    items = daily.gather_mcqs(e, plan, max(1, min(50, n)), day)
    return dict(mcqs=[m for m in items if m["id"] not in have])


@api.get("/pyqs/filters")
def pyq_filters():
    e = eng()
    s = e.state
    rows = e.ret.db.conn.execute(
        "SELECT subject, chapter, COUNT(*) n FROM chunks "
        "WHERE doc_type='prelims_pyq' GROUP BY subject, chapter ORDER BY subject, n DESC"
    ).fetchall()
    by_subj: dict[str, dict] = {}
    total = 0
    for r in rows:
        subj = r["subject"] or "General"
        top = r["chapter"] or "General"
        n = int(r["n"])
        total += n
        entry = by_subj.setdefault(subj, dict(subject=subj, count=0, topics=[]))
        entry["count"] += n
        entry["topics"].append(dict(topic=top, count=n))
    attempted = s.attempted_qids("app") | s.attempted_qids("drill") | s.attempted_qids("exam")
    seen = s.served_ids("prelims") | attempted
    mistakes = s.mistakes(unresolved_only=True, limit=200)
    uniq_mistake_qids = list(dict.fromkeys(m["qid"] for m in mistakes if not str(m["qid"]).startswith("sub")))
    bm_qids = s.bookmarked_qids()
    return dict(
        total=total,
        unseen=max(0, total - len(seen)),
        unresolved_mistakes=len(uniq_mistake_qids),
        bookmarked=len(bm_qids),
        bookmarked_ids=bm_qids,
        subjects=sorted(by_subj.values(), key=lambda x: x["subject"]),
        mistakes_preview=mistakes[:20],
    )


@api.post("/pyqs/bookmark")
def pyq_bookmark(body: dict):
    qid = str(body.get("qid") or "").strip()
    if not qid:
        raise HTTPException(400, "qid required")
    bookmarked = bool(body.get("bookmarked", True))
    eng().state.set_bookmark(qid, bookmarked)
    return dict(ok=True, bookmarked=bookmarked)


@api.get("/pyqs/bank")
def pyq_bank(subject: str = "", topic: str = "", mode: str = "unseen", limit: int = 20, offset: int = 0):
    if mode not in ("unseen", "all", "mistakes", "bookmarks"):
        raise HTTPException(400, "invalid mode")
    e = eng()
    s = e.state
    lim = max(1, min(50, limit))
    off = max(0, offset)
    if mode == "bookmarks":
        qids = s.bookmarked_qids()
        hits_map = e.ret.db.get(qids)
        parsed = []
        for qid in qids:
            h = hits_map.get(qid)
            q = parse_pyq(h) if h else None
            if q and (not subject or q.subject == subject) and (not topic or q.topic == topic):
                parsed.append(daily.mcq_dict(q))
        total = len(parsed)
        page = parsed[off:off + lim]
        return dict(mcqs=page, total=total, has_more=(off + lim < total),
                    attempts=s.attempts_for([m["id"] for m in page]))
    if mode == "mistakes":
        sql = "SELECT DISTINCT qid, subject, topic, error_tag FROM mistake_log WHERE resolved=0"
        params: list = []
        if subject:
            sql += " AND subject=?"
            params.append(subject)
        if topic:
            sql += " AND topic=?"
            params.append(topic)
        sql += " ORDER BY id DESC"
        mrows = [r for r in s._q(sql, tuple(params)) if not str(r["qid"]).startswith("sub")]
        qids = [r["qid"] for r in mrows]
        tag_map = {r["qid"]: r["error_tag"] for r in mrows}
        hits_map = e.ret.db.get(qids)
        parsed = []
        for qid in qids:
            h = hits_map.get(qid)
            q = parse_pyq(h) if h else None
            if q:
                item = daily.mcq_dict(q)
                item["error_tag"] = tag_map.get(qid, "")
                parsed.append(item)
        total = len(parsed)
        page = parsed[off:off + lim]
        return dict(mcqs=page, total=total, has_more=(off + lim < total),
                    attempts=s.attempts_for([m["id"] for m in page]))

    sql = "SELECT * FROM chunks WHERE doc_type='prelims_pyq'"
    params = []
    if subject:
        sql += " AND subject=?"
        params.append(subject)
    if topic:
        sql += " AND chapter=?"
        params.append(topic)
    sql += " ORDER BY source_file, page_start, chunk_index"
    hits = [e.ret.db._row_to_hit(r) for r in e.ret.db.conn.execute(sql, tuple(params))]
    if mode == "unseen":
        seen = s.served_ids("prelims") | s.attempted_qids("app") | s.attempted_qids("drill") | s.attempted_qids("exam")
        hits = [h for h in hits if h.id not in seen]
    parsed = [daily.mcq_dict(q) for q in (parse_pyq(h) for h in hits) if q]
    parsed.sort(key=lambda m: not bool(m.get("answer")))
    total = len(parsed)
    page = parsed[off:off + lim]
    return dict(mcqs=page, total=total, has_more=(off + lim < total),
                attempts=s.attempts_for([m["id"] for m in page]))


# ----------------------------------------------------------------------------- Mains / grading
@api.get("/mains/{qid}/skeleton")
def skeleton(qid: str, request: Request):
    llm_rate_limit(request)
    e = eng()
    cached = e.state.get_explain("sk:" + qid)
    if cached and _is_valid_cached_md(cached, "sk"):
        return dict(md=cached)
    hit = e.ret.db.get([qid]).get(qid)
    if not hit:
        raise HTTPException(404, "question not found")
    q = parse_mains(hit)
    md = e.mains_skeleton(q, hit.meta.get("topic_family") or None)
    if _is_valid_cached_md(md, "sk"):
        e.state.put_explain("sk:" + qid, md)
    return dict(md=md)


class SubmitIn(BaseModel):
    kind: str
    ref: str
    text: str
    topic: str = ""
    question: str = ""
    day: int | None = None


@api.post("/submit")
def submit(b: SubmitIn, request: Request):
    llm_rate_limit(request)
    e = eng()
    if not b.text.strip():
        raise HTTPException(400, "empty answer")
    if b.kind == "dpp":
        dpp_id = _req_int(b.ref, "ref")
        row = e.state.get_dpp(dpp_id=dpp_id)
        if not row:
            raise HTTPException(404, "DPP not found")
        fb = e.grade("dpp", row["sheet_md"], b.text, ref=b.ref, day=b.day, dpp_id=row["id"], key_md=row["key_md"],
                     topic_hint=b.topic)
    else:
        question = b.question
        if not question:
            hit = e.ret.db.get([b.ref]).get(b.ref)
            question = hit.text if hit else ""
        if not question:
            raise HTTPException(404, "question not found")
        fb = e.grade("mains", question, b.text, ref=b.ref, topic_hint=b.topic, day=b.day)
    m = re.search(r"SCORE:\s*([\d.]+)\s*/\s*10", fb)
    return dict(feedback=fb, score=float(m.group(1)) if m else None)


# ----------------------------------------------------------------------------- DPP
@api.get("/dpp/{dpp_id}")
def dpp(dpp_id: int, key: int = 0):
    row = eng().state.get_dpp(dpp_id=dpp_id)
    if not row:
        raise HTTPException(404, "DPP not found")
    return dict(id=dpp_id, sheet_md=row["sheet_md"], key_md=row["key_md"] if key else None,
                graded=bool(row["graded_at"]), feedback_md=row["feedback_md"], score=row["score"])


# ----------------------------------------------------------------------------- exam
@api.get("/exam/{exam_id}")
def exam(exam_id: int):
    e = eng()
    ex = e.state.get_exam(exam_id)
    if not ex:
        raise HTTPException(404, "exam not found")
    c = ex["content"]
    out = dict(id=exam_id, day=ex["day"], range=c["range"],
               mcqs=[dict(n=i, stem=m["stem"], options=m["options"], topic=m["topic"]) for i, m in enumerate(c["mcqs"], 1)],
               mains=[dict(id=m["id"], text=m["text"], gs_paper=m["gs_paper"]) for m in c["mains"]],
               scored=bool(ex["completed_at"]))
    if ex["completed_at"]:
        out["report_md"] = e.exam_report(exam_id)
    return out


@api.post("/exam/{exam_id}/submit")
def exam_submit(exam_id: int, body: dict):
    raw_ans = body.get("answers", {})
    if not isinstance(raw_ans, dict):
        raise HTTPException(400, "answers must be an object")
    answers = {}
    for k, v in raw_ans.items():
        if v in list("abcd"):
            answers[_req_int(k, "question number")] = v
    md = eng().score_exam(exam_id, answers, None)
    return dict(report_md=md)


@api.get("/mistakes")
def list_mistakes(unresolved_only: bool = True, due_only: bool = False, limit: int = 50):
    s = eng().state
    lim = max(1, min(200, limit))
    items = s.mistakes(unresolved_only=unresolved_only, limit=lim, due_only=due_only)
    due_count = len(s.mistakes(due_only=True, limit=200))
    open_count = len(s.mistakes(unresolved_only=True, limit=200))
    return dict(mistakes=items, open_count=open_count, due_count=due_count)


# ----------------------------------------------------------------------------- stats
@api.get("/stats")
def stats():
    e = eng()
    s = e.state
    cur = max(daily.sync_day(s), 1)
    real = "context NOT LIKE 'mains:%' AND context NOT LIKE 'dpp:%' AND user_answer<>''"
    tot = s._q(f"SELECT COUNT(*) n, COALESCE(SUM(is_correct),0) c FROM pyq_attempts WHERE {real}")[0]
    by_day = s._q(f"SELECT date(ts) d, COUNT(*) n, SUM(is_correct) c FROM pyq_attempts WHERE {real} "
                  "GROUP BY date(ts) ORDER BY d DESC LIMIT 7")[::-1]
    topics = s._q(f"SELECT subject, topic, COUNT(*) n, SUM(is_correct) c FROM pyq_attempts WHERE {real} "
                  "GROUP BY subject, topic HAVING n>=2 ORDER BY (1.0*SUM(is_correct)/COUNT(*)) ASC LIMIT 15")
    all_ch = e.ret.db.list_chapters()
    done_ch = {(c["source_file"], c["chapter"]) for c in s.all_studied_chapters()}
    n_pre = len(e.ret.db.select({"doc_type": "prelims_pyq"}))
    n_mains = len(e.ret.db.select({"doc_type": "mains_pyq"}))
    return dict(day=cur, streak=s.streak(cur), days_done=len(s.completed_days()), total_days=config.SPRINT_DAYS,
                attempts=tot["n"], correct=tot["c"], by_day=by_day, topics=topics, weak=s.weak_topics(8),
                chapters=dict(done=len(done_ch), total=len(all_ch)),
                pyq=dict(prelims_seen=len(s.served_ids("prelims")), prelims_total=n_pre,
                         mains_seen=len(s.served_ids("mains")), mains_total=n_mains),
                open_mistakes=len(s.mistakes(unresolved_only=True, limit=200)),
                due_reviews=len(s.mistakes(due_only=True, limit=200)),
                exams=s.list_exams(), read_chapters=len(s.read_chapters_set()))


# ----------------------------------------------------------------------------- chapter reader & revision notes
@api.get("/chapter")
def get_chapter(source_file: str, chapter: str, orig_chapter: str = "", page_start: int | None = None,
                page_end: int | None = None):
    e = eng()
    lookup = orig_chapter or chapter
    ch_list = [c for c in e.ret.db.list_chapters() if c["source_file"] == source_file and c["chapter"] == lookup]
    if not ch_list:
        ch_list = [c for c in e.ret.db.list_chapters() if c["source_file"] == source_file]
    if not ch_list:
        raise HTTPException(404, "chapter not found")
    ch = dict(ch_list[0])
    hits = e.ret.get_chapter_chunks(ch["source_path"], ch["chapter"])
    if page_start is not None and page_end is not None:
        sliced = [h for h in hits if page_start <= int(h.meta.get("page_start", 0) or 0) <= page_end]
        if sliced:
            hits = sliced
        ch["ps"], ch["pe"] = page_start, page_end
    ch["chapter"] = chapter
    chunks = [
        dict(
            page_start=h.meta.get("page_start", 0),
            page_end=h.meta.get("page_end", 0),
            section=h.meta.get("section", ""),
            text=h.text,
        )
        for h in hits
    ]
    return dict(chapter=ch, chunks=chunks)


@api.post("/chapter/read")
def chapter_read(body: dict):
    s = eng().state
    sf = str(body.get("source_file", ""))
    ch = str(body.get("chapter", ""))
    day = int(body.get("day", s.get_day()))
    read = bool(body.get("read", True))
    if not sf or not ch:
        raise HTTPException(400, "source_file and chapter required")
    s.mark_chapter_read(sf, ch, day, read)
    return dict(ok=True, read=read)


@api.get("/chapters")
def list_chapters(subject_family: str = "", class_level: int = 0, q: str = ""):
    e = eng()
    s = e.state
    all_ch = e.ret.db.list_chapters()
    read_set = s.read_chapters_set()
    ql = q.strip().lower()
    items = []
    families = set()
    classes = set()
    for c in all_ch:
        families.add(c["subject_family"])
        if c["class_level"]:
            classes.add(int(c["class_level"]))
        if subject_family and c["subject_family"] != subject_family:
            continue
        if class_level and int(c["class_level"] or 0) != class_level:
            continue
        if ql and ql not in c["chapter"].lower() and ql not in c["subject"].lower() and ql not in c["source_file"].lower():
            continue
        sf, ch = c["source_file"], c["chapter"]
        has_custom = s.get_custom_note(sf, ch) is not None
        has_saved = bool(s.notes_path_for(sf, ch))
        items.append(dict(
            subject=c["subject"],
            subject_family=c["subject_family"],
            class_level=c["class_level"],
            source_file=sf,
            chapter=ch,
            ps=c["ps"],
            pe=c["pe"],
            n=c["n"],
            read=(sf, ch) in read_set,
            has_notes=has_custom or has_saved,
            has_custom=has_custom,
        ))
    ordered_fams = [f for f in config.SUBJECT_ORDER if f in families] + sorted(f for f in families if f not in config.SUBJECT_ORDER)
    return dict(
        chapters=items,
        total=len(all_ch),
        read_count=len(read_set),
        families=ordered_fams,
        classes=sorted(classes),
    )


@api.post("/chapter/notes")
def chapter_notes(body: dict, request: Request):
    sf = str(body.get("source_file", "")).strip()
    ch = str(body.get("chapter", "")).strip()
    if not sf or not ch:
        raise HTTPException(400, "source_file and chapter required")
    e = eng()
    s = e.state
    force = bool(body.get("force", False))
    custom = s.get_custom_note(sf, ch)
    if not force:
        np_str = s.notes_path_for(sf, ch)
        if np_str:
            from pathlib import Path
            p = Path(np_str)
            if p.exists():
                return dict(source_file=sf, chapter=ch, md=p.read_text(encoding="utf-8"), custom_md=custom)
    ch_meta = next((c for c in e.ret.db.list_chapters() if c["source_file"] == sf and c["chapter"] == ch), None)
    if not ch_meta:
        raise HTTPException(404, "chapter not found")
    if e.llm.available:
        llm_rate_limit(request)
    cur_day = max(daily.sync_day(s), 1)
    md = e.notes(
        ch_meta["subject"], ch_meta["class_level"], ch,
        day=cur_day, chapter=dict(ch_meta), source_file=sf,
    )
    return dict(source_file=sf, chapter=ch, subject=ch_meta["subject"], class_level=ch_meta["class_level"],
                md=md, custom_md=custom)


@api.get("/notes")
def list_notes():
    e = eng()
    s = e.state
    from pathlib import Path
    rows = s.list_studied_notes()
    seen = set()
    items = []
    for r in rows:
        key = (r["source_file"], r["chapter"])
        if key in seen:
            continue
        seen.add(key)
        custom = s.get_custom_note(r["source_file"], r["chapter"])
        md = custom
        if md is None and r.get("notes_path") and Path(r["notes_path"]).exists():
            md = Path(r["notes_path"]).read_text(encoding="utf-8")
        items.append(dict(
            day=r["day"], subject=r["subject"], subject_family=r["subject_family"],
            class_level=r["class_level"], source_file=r["source_file"], chapter=r["chapter"],
            pages=r["pages"], has_custom=custom is not None, md=md or "",
        ))
    return dict(notes=items)


@api.post("/notes/save")
def save_note(body: dict):
    sf = str(body.get("source_file", ""))
    ch = str(body.get("chapter", ""))
    md = str(body.get("md", ""))
    if not sf or not ch:
        raise HTTPException(400, "source_file and chapter required")
    eng().state.save_custom_note(sf, ch, md)
    return dict(ok=True)


# ----------------------------------------------------------------------------- RAG AI Agent & corpus search
class ChatIn(BaseModel):
    question: str
    scope: str = "today"
    day: int | None = None
    history: list[dict] = []


@api.post("/chat")
def chat(b: ChatIn, request: Request):
    llm_rate_limit(request)
    e = eng()
    day = b.day or max(daily.sync_day(e.state), 1)
    return e.chat(b.question, scope=b.scope, day=day, history=b.history)


@api.get("/search")
def corpus_search(q: str, doc_type: str = "", subject_family: str = "", k: int = 12):
    if not q.strip():
        return dict(hits=[])
    e = eng()
    dt_filter = doc_type if doc_type in ("ncert", "prelims_pyq", "mains_pyq") else None
    fam_filter = [subject_family] if subject_family else None
    hits = e.ret.search(q.strip(), k=min(25, max(1, k)), doc_type=dt_filter, subject_family=fam_filter)
    return dict(hits=[
        dict(
            id=h.id,
            doc_type=h.meta.get("doc_type", ""),
            subject=h.meta.get("subject", ""),
            subject_family=h.meta.get("subject_family", ""),
            source_file=h.meta.get("source_file", ""),
            chapter=h.meta.get("chapter_or_topic", ""),
            page_start=h.meta.get("page_start", 0),
            page_end=h.meta.get("page_end", 0),
            text=h.text,
        )
        for h in hits
    ])


# ----------------------------------------------------------------------------- Settings & plan management
@api.get("/settings")
def get_settings():
    e = eng()
    s = e.state
    provider, model, api_key, base_url = e.llm.cfg()
    masked = (api_key[:4] + "..." + api_key[-4:]) if len(api_key) > 10 else ("****" if api_key else "")
    ollama_models = e.llm.ollama_models()
    freellm_models = e.llm.freellm_models()
    ollama_url = (s.get_meta("ollama_url") if s else None) or config.OLLAMA_URL
    freellm_url = e.llm.freellm_url()
    return dict(
        provider=provider,
        model=model,
        has_key=bool(api_key),
        masked_key=masked,
        ollama_url=ollama_url,
        ollama_models=ollama_models,
        freellm_url=freellm_url,
        freellm_models=freellm_models,
        available=e.llm.available,
        default_models=config._DEFAULT_MODEL,
        daily_mcqs=config.DAILY_MCQS,
        daily_mains=config.DAILY_MAINS,
        pin_required=bool(config.APP_PIN),
    )


@api.post("/settings")
def save_settings(body: dict):
    s = eng().state
    prev_prov = (s.get_meta("llm_provider") or config.LLM_PROVIDER).lower().strip()
    prov = prev_prov
    if "provider" in body and body["provider"]:
        p = str(body["provider"]).lower().strip()
        if p not in ("freellm", "groq", "mistral", "gemini", "openai", "anthropic", "ollama"):
            raise HTTPException(400, "unsupported provider")
        s.set_meta("llm_provider", p)
        prov = p
        if prov != prev_prov and s.get_meta("llm_api_key"):
            s.set_meta("llm_api_key", "")
    if "model" in body:
        m = str(body["model"]).strip()
        s.set_meta("llm_model", m)
    if "api_key" in body:
        k = str(body["api_key"]).strip()
        if k != "__KEEP__":
            s.set_meta(f"llm_api_key_{prov}", k)
            s.set_meta("llm_api_key", "")
    if "ollama_url" in body and body["ollama_url"]:
        s.set_meta("ollama_url", str(body["ollama_url"]).strip())
    if "freellm_url" in body and body["freellm_url"]:
        s.set_meta("freellm_url", str(body["freellm_url"]).strip())
    return dict(ok=True, available=eng().llm.available)


@api.post("/settings/test")
def test_settings():
    e = eng()
    provider, model, api_key, ollama_url = e.llm.cfg()
    if not e.llm._provider_available(provider):
        return dict(ok=False, msg=f"No API key or service configured for {provider}.")
    try:
        out = e.llm._call_provider(
            provider, model, api_key, ollama_url,
            "Reply with exactly: OK", "You are a connection test.", 20, 0.0,
        )
        return dict(ok=True, msg=f"{provider} ({model}): {out.strip()[:120]}")
    except Exception as ex:
        return dict(ok=False, msg=str(ex)[:220])


@api.post("/plan/rebuild")
def rebuild_plan():
    e = eng()
    rows = planner.build_plan(e.state, db=e.ret.db)
    return dict(ok=True, days=len(rows))


# ----------------------------------------------------------------------------- admin: deploy the index
def _admin(x_admin: str):
    if not config.ADMIN_TOKEN or not hmac.compare_digest(x_admin, config.ADMIN_TOKEN):
        raise HTTPException(403, "admin disabled or bad token")


@open_api.get("/admin/status")
def admin_status(x_admin: str = Header(default="")):
    _admin(x_admin)
    e = eng()
    return dict(chunks=e.ret.db.count(), vectors_file=config.VECTORS_FILE.exists(),
                data_dir=str(config.DATA_DIR), sprint_started=bool(e.state.get_meta("sprint_started")))


MAX_UPLOAD_BYTES = 100 * 1024 * 1024
MAX_UNCOMPRESSED_BYTES = 250 * 1024 * 1024


@open_api.post("/admin/upload")
async def admin_upload(request: Request, x_admin: str = Header(default="")):
    """Body = deploy_bundle.zip (corpus.sqlite + vectors.npz). Streams to disk, swaps files in, restarts."""
    _admin(x_admin)
    tmp = config.DATA_DIR / "upload.zip"
    size = 0
    try:
        with open(tmp, "wb") as f:
            async for chunk in request.stream():
                size += len(chunk)
                if size > MAX_UPLOAD_BYTES:
                    raise HTTPException(413, "upload exceeds 100 MB limit")
                f.write(chunk)
    except HTTPException:
        tmp.unlink(missing_ok=True)
        raise
    allowed = {"corpus.sqlite", "vectors.npz"}
    done = []
    try:
        with zipfile.ZipFile(tmp) as z:
            total_uncomp = sum(info.file_size for info in z.infolist() if os.path.basename(info.filename) in allowed)
            if total_uncomp > MAX_UNCOMPRESSED_BYTES:
                raise HTTPException(413, "uncompressed upload exceeds 250 MB limit")
            for name in z.namelist():
                base = os.path.basename(name)
                if base in allowed:
                    target = config.DATA_DIR / base
                    with z.open(name) as src, open(str(target) + ".new", "wb") as dst:
                        while blk := src.read(1 << 20):
                            dst.write(blk)
                    os.replace(str(target) + ".new", target)
                    done.append(base)
    except zipfile.BadZipFile:
        raise HTTPException(400, "invalid zip file")
    finally:
        tmp.unlink(missing_ok=True)
    for ext in ("-wal", "-shm"):
        (config.DATA_DIR / ("corpus.sqlite" + ext)).unlink(missing_ok=True)
    try:                                   # chapter list changed -> the 75-day plan must be rebuilt
        c = sqlite3.connect(str(config.STATE_DB), timeout=30)
        c.execute("DELETE FROM plan_days") if c.execute("SELECT name FROM sqlite_master WHERE name='plan_days'").fetchone() else None
        c.commit(); c.close()
    except Exception:
        pass
    # Reload StudyEngine in-process instead of exiting (ephemeral containers like Render wipe /data on exit)
    global _engine
    with _elock:
        _engine = None
    e = eng()
    return dict(ok=True, replaced=done, chunks=e.ret.db.count(), vectors_file=config.VECTORS_FILE.exists(),
                note="index reloaded in-process")


# ----------------------------------------------------------------------------- built-in 5 AM scheduler
def scheduler_loop():
    last_try: dict[int, float] = {}
    while True:
        try:
            e = eng()
            s = e.state
            if s.get_meta("sprint_started") and e.ret.db.count() > 0 and config.now().hour >= config.DAILY_HOUR:
                d = daily.sync_day(s)
                if d >= 1 and s.get_packet(d) is None:
                    g = _gen.get(d)
                    if not (g and g["state"] == "running") and time.time() - last_try.get(d, 0) > 1800:
                        last_try[d] = time.time()
                        print(f"[scheduler] generating day {d}")
                        start_generation(d, notify=True)
        except Exception as ex:
            print("[scheduler]", ex)
        time.sleep(60)


# (startup handled by lifespan)


# ----------------------------------------------------------------------------- static / PWA
app.include_router(open_api)
app.include_router(api)


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html", headers={"Cache-Control": "no-cache"})


@app.get("/sw.js")
def sw():
    return FileResponse(STATIC / "sw.js", media_type="application/javascript", headers={"Cache-Control": "no-cache"})


@app.get("/manifest.webmanifest")
def manifest():
    return FileResponse(STATIC / "manifest.webmanifest", media_type="application/manifest+json")


def make_icons():
    d = STATIC / "icons"
    d.mkdir(parents=True, exist_ok=True)
    try:
        from PIL import Image, ImageDraw, ImageFont
    except ImportError:
        return
    for size in (192, 512):
        p = d / f"icon-{size}.png"
        if p.exists():
            continue
        img = Image.new("RGB", (size, size))
        px = img.load()
        for y in range(size):                     # diagonal indigo -> violet gradient
            for x in range(size):
                t = (x + y) / (2 * size)
                px[x, y] = (int(90 + 90 * t), int(110 - 20 * t), int(255 - 40 * t))
        dr = ImageDraw.Draw(img)
        try:
            font = ImageFont.truetype("arialbd.ttf", int(size * 0.5))
        except OSError:
            font = ImageFont.load_default()
        dr.text((size / 2, size / 2), "75", fill="white", font=font, anchor="mm")
        img.save(p)


make_icons()
app.mount("/static", StaticFiles(directory=str(STATIC)), name="static")


def lan_ip() -> str:
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        return s.getsockname()[0]
    except OSError:
        return "localhost"


if __name__ == "__main__":
    import uvicorn
    print(f"\n  UPSC app running.  On your phone (same Wi-Fi) open:  http://{lan_ip()}:{config.SERVER_PORT}")
    if not config.APP_PIN:
        print("  (no UPSC_PIN set - anyone on your network can open the app)")
    uvicorn.run(app, host=config.SERVER_HOST, port=config.SERVER_PORT, log_level="warning")
