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

from fastapi import APIRouter, Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

import config
import daily
import planner
from study_engine import parse_mains, parse_pyq

app = FastAPI(title="UPSC 75-Day Study App")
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


def llm_rate_limit(req: Request, max_per_min: int = 20) -> None:
    ip, now = client_ip(req), time.time()
    with _llm_lock:
        recent = [t for t in _llm_hits.get(ip, []) if now - t < 60.0]
        if len(recent) >= max_per_min:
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
    fl = [t for t in _fails.get(ip, []) if now - t < 900]
    _fails[ip] = fl
    _all_fails[:] = [t for t in _all_fails if now - t < 3600]
    if len(fl) >= 5 or len(_all_fails) >= 40:
        raise HTTPException(429, "Too many attempts. Try again in 15 minutes.")
    if not config.APP_PIN or hmac.compare_digest(str(body.get("pin", "")), config.APP_PIN):
        return dict(token=make_token())
    fl.append(now)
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
        planner.build_plan(s)
    return day_payload(day, day, bool(retry))


@api.get("/day/{n}")
def get_day(n: int, retry: int = 0):
    s = eng().state
    cur = max(daily.sync_day(s), 1)
    return day_payload(n, cur, bool(retry))


@api.get("/plan")
def plan():
    s = eng().state
    cur = max(daily.sync_day(s), 1)
    if planner._plan_is_stale(s):
        planner.build_plan(s)
    done, have = s.completed_days(), s.packet_days()
    rows = []
    for d in range(1, config.SPRINT_DAYS + 1):
        p = s.get_plan_day(d) or {}
        titles = [i["chapter"] for i in p.get("items", [])]
        rows.append(dict(day=d, kind=p.get("kind"), block=p.get("block"), titles=titles[:3],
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


@api.post("/complete")
def complete(body: dict):
    s = eng().state
    s.mark_complete(int(body["day"]), bool(body.get("done", True)))
    return dict(ok=True, streak=s.streak(int(body["day"])))


@api.post("/shift")
def shift(body: dict):
    """Fell behind? shift the whole schedule (delta=-1 repeats today's content tomorrow)."""
    s = eng().state
    new = max(1, daily.sync_day(s) + int(body.get("delta", -1)))
    s.set_day(new)
    return dict(day=new)


@api.post("/regenerate")
def regenerate(body: dict):
    s = eng().state
    day = int(body["day"])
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


@api.post("/explain")
def explain(body: dict, request: Request):
    llm_rate_limit(request)
    e = eng()
    qid = body["qid"]
    cached = e.state.get_explain("q:" + qid)
    if cached:
        return dict(md=cached)
    md = e.explain_pyq(_load_pyq(qid))
    if not md.startswith("⚠"):
        e.state.put_explain("q:" + qid, md)
    return dict(md=md)


@api.post("/more_mcqs")
def more_mcqs(body: dict):
    e = eng()
    day = int(body["day"])
    pk = e.state.get_packet(day) or {}
    plan = pk.get("plan", {})
    have = {m["id"] for m in pk.get("mcqs", [])}
    items = daily.gather_mcqs(e, plan, int(body.get("n", 10)), day)
    return dict(mcqs=[m for m in items if m["id"] not in have])


# ----------------------------------------------------------------------------- Mains / grading
@api.get("/mains/{qid}/skeleton")
def skeleton(qid: str, request: Request):
    llm_rate_limit(request)
    e = eng()
    cached = e.state.get_explain("sk:" + qid)
    if cached:
        return dict(md=cached)
    hit = e.ret.db.get([qid]).get(qid)
    if not hit:
        raise HTTPException(404, "question not found")
    q = parse_mains(hit)
    md = e.mains_skeleton(q, hit.meta.get("topic_family") or None)
    if not md.startswith("⚠"):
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
        row = e.state.get_dpp(dpp_id=int(b.ref))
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
    answers = {int(k): v for k, v in body.get("answers", {}).items() if v in list("abcd")}
    md = eng().score_exam(exam_id, answers, None)
    return dict(report_md=md)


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
    provider, model, api_key, ollama_url = e.llm.cfg()
    masked = (api_key[:4] + "..." + api_key[-4:]) if len(api_key) > 10 else ("****" if api_key else "")
    ollama_models = e.llm.ollama_models()
    return dict(
        provider=provider,
        model=model,
        has_key=bool(api_key),
        masked_key=masked,
        ollama_url=ollama_url,
        ollama_models=ollama_models,
        available=e.llm.available,
        default_models=config._DEFAULT_MODEL,
        daily_mcqs=config.DAILY_MCQS,
        daily_mains=config.DAILY_MAINS,
    )


@api.post("/settings")
def save_settings(body: dict):
    s = eng().state
    if "provider" in body and body["provider"]:
        p = str(body["provider"]).lower().strip()
        if p not in ("groq", "mistral", "gemini", "openai", "anthropic", "ollama"):
            raise HTTPException(400, "unsupported provider")
        s.set_meta("llm_provider", p)
    if "model" in body:
        m = str(body["model"]).strip()
        s.set_meta("llm_model", m)
    if "api_key" in body:
        k = str(body["api_key"]).strip()
        if k != "__KEEP__":
            s.set_meta("llm_api_key", k)
    if "ollama_url" in body and body["ollama_url"]:
        s.set_meta("ollama_url", str(body["ollama_url"]).strip())
    return dict(ok=True, available=eng().llm.available)


@api.post("/settings/test")
def test_settings():
    e = eng()
    if not e.llm.available:
        return dict(ok=False, msg="No API key configured for the selected provider.")
    try:
        out = e.llm.complete("Reply with exactly: OK", system="You are a connection test.", max_tokens=20, temperature=0.0)
        return dict(ok=True, msg=out[:120])
    except Exception as ex:
        return dict(ok=False, msg=str(ex)[:200])


@api.post("/plan/rebuild")
def rebuild_plan():
    s = eng().state
    rows = planner.build_plan(s)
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
    with zipfile.ZipFile(tmp) as z:
        for name in z.namelist():
            base = os.path.basename(name)
            if base in allowed:
                target = config.DATA_DIR / base
                with z.open(name) as src, open(str(target) + ".new", "wb") as dst:
                    while blk := src.read(1 << 20):
                        dst.write(blk)
                os.replace(str(target) + ".new", target)
                done.append(base)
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


@app.on_event("startup")
def _startup():
    if config.CLOUD and not config.APP_PIN:
        raise RuntimeError("UPSC_PIN (your passphrase) must be set for a cloud deployment.")
    threading.Thread(target=scheduler_loop, daemon=True).start()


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
