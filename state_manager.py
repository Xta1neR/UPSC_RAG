"""
state_manager.py - persistent study state (SQLite) + JSON export + JSONL event log.

Tables: meta, plan_days, studied_log, pyq_attempts, mistake_log, served_items,
        dpp_history, submissions, monthly_exams
"""
from __future__ import annotations

import datetime as dt
import json
import sqlite3
import threading
from pathlib import Path

import config

SCHEMA = """
CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE IF NOT EXISTS plan_days(day INTEGER PRIMARY KEY, kind TEXT, block INTEGER, payload TEXT);
CREATE TABLE IF NOT EXISTS studied_log(
    id INTEGER PRIMARY KEY AUTOINCREMENT, day INTEGER, date TEXT, stage TEXT,
    subject TEXT, subject_family TEXT, class_level INTEGER, source_file TEXT,
    chapter TEXT, pages TEXT, notes_path TEXT);
CREATE TABLE IF NOT EXISTS pyq_attempts(
    id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT, day INTEGER, context TEXT, qid TEXT,
    doc_type TEXT, subject TEXT, topic TEXT, source_file TEXT, page INTEGER,
    user_answer TEXT, correct_answer TEXT, is_correct INTEGER, error_tag TEXT);
CREATE TABLE IF NOT EXISTS mistake_log(
    id INTEGER PRIMARY KEY AUTOINCREMENT, attempt_id INTEGER, ts TEXT, day INTEGER, qid TEXT,
    subject TEXT, topic TEXT, error_tag TEXT, resolved INTEGER DEFAULT 0, note TEXT,
    review_stage INTEGER DEFAULT 0, next_review_at TEXT);
CREATE TABLE IF NOT EXISTS served_items(kind TEXT, item_id TEXT, day INTEGER, PRIMARY KEY(kind,item_id));
CREATE TABLE IF NOT EXISTS dpp_history(
    id INTEGER PRIMARY KEY AUTOINCREMENT, week_no INTEGER, pack_day INTEGER, sheet_no INTEGER,
    study_day INTEGER, topics TEXT, sheet_md TEXT, key_md TEXT, created TEXT,
    answer_text TEXT, feedback_md TEXT, score REAL, graded_at TEXT);
CREATE TABLE IF NOT EXISTS submissions(
    id INTEGER PRIMARY KEY AUTOINCREMENT, kind TEXT, ref TEXT, day INTEGER, question TEXT,
    answer_text TEXT, feedback_md TEXT, score REAL, ts TEXT);
CREATE TABLE IF NOT EXISTS daily_packets(day INTEGER PRIMARY KEY, generated_at TEXT, payload TEXT);
CREATE TABLE IF NOT EXISTS day_status(day INTEGER PRIMARY KEY, completed_at TEXT);
CREATE TABLE IF NOT EXISTS explain_cache(key TEXT PRIMARY KEY, md TEXT, ts TEXT);
CREATE TABLE IF NOT EXISTS monthly_exams(
    id INTEGER PRIMARY KEY AUTOINCREMENT, block_no INTEGER, day INTEGER, created TEXT,
    content_json TEXT, score REAL, max_score REAL, weakness_json TEXT, completed_at TEXT);
CREATE TABLE IF NOT EXISTS chapter_reads(
    source_file TEXT, chapter TEXT, day INTEGER, read_at TEXT, PRIMARY KEY(source_file, chapter));
CREATE TABLE IF NOT EXISTS custom_notes(
    source_file TEXT, chapter TEXT, md TEXT, updated_at TEXT, PRIMARY KEY(source_file, chapter));
CREATE TABLE IF NOT EXISTS bookmarks(
    qid TEXT PRIMARY KEY, created_at TEXT);
"""


def _now() -> str:
    return dt.datetime.now().isoformat(timespec="seconds")


class StateManager:
    def __init__(self, path=config.STATE_DB):
        self._path, self._tl = str(path), threading.local()
        self.conn.executescript(SCHEMA)
        for col_sql in (
            "ALTER TABLE mistake_log ADD COLUMN review_stage INTEGER DEFAULT 0",
            "ALTER TABLE mistake_log ADD COLUMN next_review_at TEXT",
        ):
            try:
                self.conn.execute(col_sql)
                self.conn.commit()
            except sqlite3.OperationalError:
                pass
        if self.get_meta("day") is None:
            self.set_meta("day", "1")
            self.set_meta("start_date", config.today().isoformat())

    # ------------------------------------------------------------------ infra
    @property
    def conn(self):
        """One SQLite connection per thread (the web server is multi-threaded)."""
        c = getattr(self._tl, "c", None)
        if c is None:
            c = sqlite3.connect(self._path, timeout=30)
            c.row_factory = sqlite3.Row
            c.execute("PRAGMA journal_mode=WAL")
            self._tl.c = c
        return c

    def _x(self, sql, params=()):
        cur = self.conn.execute(sql, params)
        self.conn.commit()
        return cur

    def _q(self, sql, params=()):
        return [dict(r) for r in self.conn.execute(sql, params)]

    def log_event(self, event: str, **payload):
        with open(config.LOG_DIR / "events.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(dict(ts=_now(), event=event, **payload), ensure_ascii=False, default=str) + "\n")

    def get_meta(self, key):
        r = self.conn.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
        return r[0] if r else None

    def set_meta(self, key, value):
        self._x("INSERT OR REPLACE INTO meta VALUES(?,?)", (key, str(value)))

    # ------------------------------------------------------------------ day
    def get_day(self) -> int:
        return int(self.get_meta("day"))

    def set_day(self, n: int):
        """Jump to day n and re-anchor the calendar so that *today* == day n."""
        self.set_meta("day", n)
        self.set_meta("start_date", (config.today() - dt.timedelta(days=n - 1)).isoformat())
        self.log_event("set_day", day=n)

    def start_sprint(self, start: dt.date | None = None):
        """Day 1 = `start` (default today). Before that date the daily job reports 'not started'."""
        start = start or config.today()
        self.set_meta("start_date", start.isoformat())
        self.set_meta("day", 1)
        self.set_meta("sprint_started", "1")
        self.log_event("start_sprint", start=start.isoformat())

    def advance_day(self) -> int:
        d = self.get_day() + 1
        self.set_day(d)
        return d

    def mode(self) -> str:
        return "sprint" if self.get_day() <= config.SPRINT_DAYS else "revision"

    # ------------------------------------------------------------------ plan
    def save_plan(self, rows: list[dict]):
        self._x("DELETE FROM plan_days")
        self.conn.executemany("INSERT INTO plan_days VALUES(?,?,?,?)",
                              [(r["day"], r["kind"], r["block"], json.dumps(r, ensure_ascii=False)) for r in rows])
        self.conn.commit()

    def get_plan_day(self, day: int) -> dict | None:
        r = self.conn.execute("SELECT payload FROM plan_days WHERE day=?", (day,)).fetchone()
        return json.loads(r[0]) if r else None

    def plan_exists(self) -> bool:
        return self.conn.execute("SELECT COUNT(*) FROM plan_days").fetchone()[0] > 0

    # ------------------------------------------------------------------ studied log
    def log_study(self, day, stage, subject, family, class_level, source_file, chapter, pages="", notes_path=""):
        self._x("INSERT INTO studied_log(day,date,stage,subject,subject_family,class_level,source_file,chapter,pages,notes_path)"
                " VALUES(?,?,?,?,?,?,?,?,?,?)",
                (day, config.today().isoformat(), stage, subject, family, class_level, source_file, chapter, pages, notes_path))
        self.log_event("studied", day=day, stage=stage, chapter=chapter, file=source_file)

    def studied_range(self, d1: int, d2: int) -> list[dict]:
        return self._q("SELECT * FROM studied_log WHERE day BETWEEN ? AND ? ORDER BY day, id", (d1, d2))

    def studied_days(self, before_day: int, n: int) -> list[int]:
        """Last n distinct days (< before_day) that have study entries, ascending."""
        rows = self._q("SELECT DISTINCT day FROM studied_log WHERE day<? AND stage='notes' ORDER BY day DESC LIMIT ?",
                       (before_day, n))
        return sorted(r["day"] for r in rows)

    def all_studied_chapters(self) -> list[dict]:
        return self._q("SELECT subject, subject_family, class_level, source_file, chapter, MIN(day) first_day "
                       "FROM studied_log WHERE stage='notes' GROUP BY source_file, chapter ORDER BY first_day, id")

    # ------------------------------------------------------------------ attempts & mistakes
    def record_attempt(self, *, day, context, qid, doc_type, subject, topic, source_file, page,
                       user_answer, correct_answer, error_tag: str | None = None) -> int:
        ok = int(bool(user_answer) and bool(correct_answer) and user_answer.lower() == correct_answer.lower())
        cur = self._x("INSERT INTO pyq_attempts(ts,day,context,qid,doc_type,subject,topic,source_file,page,"
                      "user_answer,correct_answer,is_correct,error_tag) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",
                      (_now(), day, context, qid, doc_type, subject, topic, source_file, page,
                       user_answer, correct_answer, ok, None if ok else error_tag))
        aid = cur.lastrowid
        if ok:  # a correct re-attempt resolves older mistakes and schedules 3/7/14-day spaced review
            rows = self._q("SELECT id, COALESCE(review_stage, 0) st FROM mistake_log WHERE qid=?", (qid,))
            for r in rows:
                nxt_stage = int(r["st"]) + 1
                days_gap = {1: 3, 2: 7, 3: 14}.get(nxt_stage, 30)
                nxt_date = (config.today() + dt.timedelta(days=days_gap)).isoformat()
                self._x("UPDATE mistake_log SET resolved=1, review_stage=?, next_review_at=? WHERE id=?",
                        (nxt_stage, nxt_date, r["id"]))
        elif user_answer:
            tag = error_tag if error_tag in config.ERROR_TAGS else "concept_gap"
            self._x("INSERT INTO mistake_log(attempt_id,ts,day,qid,subject,topic,error_tag,review_stage,next_review_at) "
                    "VALUES(?,?,?,?,?,?,?,0,?)",
                    (aid, _now(), day, qid, subject, topic, tag, config.today().isoformat()))
        self.log_event("attempt", qid=qid, ok=ok, topic=topic, tag=error_tag)
        return aid

    def set_error_tag(self, attempt_id: int, tag: str):
        self._x("UPDATE pyq_attempts SET error_tag=? WHERE id=?", (tag, attempt_id))
        self._x("UPDATE mistake_log SET error_tag=? WHERE attempt_id=?", (tag, attempt_id))

    def attempted_qids(self, context_prefix: str | None = None) -> set[str]:
        sql, p = "SELECT DISTINCT qid FROM pyq_attempts", ()
        if context_prefix:
            sql += " WHERE context LIKE ?"
            p = (context_prefix + "%",)
        return {r["qid"] for r in self._q(sql, p)}

    def topic_stats(self, day_from: int = 0, day_to: int = 10**6) -> list[dict]:
        return self._q("SELECT subject, topic, COUNT(*) attempted, SUM(is_correct) correct "
                       "FROM pyq_attempts WHERE day BETWEEN ? AND ? AND user_answer IS NOT NULL AND user_answer<>'' "
                       "GROUP BY subject, topic", (day_from, day_to))

    def weak_topics(self, limit=10) -> list[dict]:
        rows = self._q("SELECT subject, topic, COUNT(*) n, GROUP_CONCAT(error_tag) tags FROM mistake_log "
                       "WHERE resolved=0 GROUP BY subject, topic ORDER BY n DESC LIMIT ?", (limit,))
        for r in rows:
            tags = (r.pop("tags") or "").split(",")
            r["dominant_error"] = max(set(tags), key=tags.count) if tags and tags[0] else ""
        return rows

    def mistakes(self, unresolved_only=True, limit=50, due_only=False) -> list[dict]:
        today_s = config.today().isoformat()
        if due_only:
            return self._q(
                "SELECT * FROM mistake_log WHERE resolved=0 OR (next_review_at IS NOT NULL AND next_review_at<=?) "
                "ORDER BY resolved ASC, next_review_at ASC, id DESC LIMIT ?",
                (today_s, limit),
            )
        sql = "SELECT * FROM mistake_log" + (" WHERE resolved=0" if unresolved_only else "") + " ORDER BY id DESC LIMIT ?"
        return self._q(sql, (limit,))

    # ------------------------------------------------------------------ served (coverage)
    def mark_served(self, kind: str, item_id: str, day: int):
        self._x("INSERT OR IGNORE INTO served_items VALUES(?,?,?)", (kind, item_id, day))

    def served_ids(self, kind: str) -> set[str]:
        return {r["item_id"] for r in self._q("SELECT item_id FROM served_items WHERE kind=?", (kind,))}

    # ------------------------------------------------------------------ DPP
    def save_dpp(self, week_no, pack_day, sheet_no, study_day, topics, sheet_md, key_md) -> int:
        self._x("DELETE FROM dpp_history WHERE pack_day=? AND sheet_no=?", (pack_day, sheet_no))
        return self._x("INSERT INTO dpp_history(week_no,pack_day,sheet_no,study_day,topics,sheet_md,key_md,created)"
                       " VALUES(?,?,?,?,?,?,?,?)",
                       (week_no, pack_day, sheet_no, study_day, json.dumps(topics, ensure_ascii=False),
                        sheet_md, key_md, _now())).lastrowid

    def get_dpp(self, dpp_id: int | None = None, pack_day: int | None = None, sheet_no: int | None = None):
        if dpp_id:
            r = self._q("SELECT * FROM dpp_history WHERE id=?", (dpp_id,))
        else:
            r = self._q("SELECT * FROM dpp_history WHERE pack_day=? AND sheet_no=?", (pack_day, sheet_no))
        return r[0] if r else None

    def list_dpps(self) -> list[dict]:
        return self._q("SELECT id,week_no,pack_day,sheet_no,study_day,created,score,graded_at "
                       "FROM dpp_history ORDER BY pack_day, sheet_no")

    def save_dpp_feedback(self, dpp_id, answer_text, feedback_md, score):
        self._x("UPDATE dpp_history SET answer_text=?, feedback_md=?, score=?, graded_at=? WHERE id=?",
                (answer_text, feedback_md, score, _now(), dpp_id))

    # ------------------------------------------------------------------ submissions
    def save_submission(self, kind, ref, day, question, answer_text, feedback_md, score) -> int:
        return self._x("INSERT INTO submissions(kind,ref,day,question,answer_text,feedback_md,score,ts) "
                       "VALUES(?,?,?,?,?,?,?,?)", (kind, ref, day, question, answer_text, feedback_md, score, _now())).lastrowid

    # ------------------------------------------------------------------ exams
    def save_exam(self, block_no, day, content: dict) -> int:
        return self._x("INSERT INTO monthly_exams(block_no,day,created,content_json) VALUES(?,?,?,?)",
                       (block_no, day, _now(), json.dumps(content, ensure_ascii=False))).lastrowid

    def get_exam(self, exam_id: int | None = None, day: int | None = None) -> dict | None:
        if exam_id:
            r = self._q("SELECT * FROM monthly_exams WHERE id=?", (exam_id,))
        else:
            r = self._q("SELECT * FROM monthly_exams WHERE day=? ORDER BY id DESC LIMIT 1", (day,))
        if not r:
            return None
        r = r[0]
        r["content"] = json.loads(r["content_json"])
        return r

    def finish_exam(self, exam_id, score, max_score, weakness: dict):
        self._x("UPDATE monthly_exams SET score=?, max_score=?, weakness_json=?, completed_at=? WHERE id=?",
                (score, max_score, json.dumps(weakness, ensure_ascii=False), _now(), exam_id))
        self.set_meta("revision_priority", json.dumps(weakness.get("priority", []), ensure_ascii=False))

    def list_exams(self) -> list[dict]:
        return self._q("SELECT id,block_no,day,created,score,max_score,completed_at FROM monthly_exams ORDER BY id")

    def revision_priority(self) -> list[dict]:
        v = self.get_meta("revision_priority")
        return json.loads(v) if v else []

    # ------------------------------------------------------------------ export
    def export_json(self, path: Path | None = None) -> Path:
        path = Path(path) if path else config.EXPORT_DIR / f"state_{config.today()}.json"
        dump = {"day": self.get_day(), "mode": self.mode(), "exported": _now()}
        for t in ("studied_log", "pyq_attempts", "mistake_log", "dpp_history", "submissions", "monthly_exams"):
            dump[t] = self._q(f"SELECT * FROM {t}")
        path.write_text(json.dumps(dump, indent=2, ensure_ascii=False), encoding="utf-8")
        return path

    # ------------------------------------------------------------------ daily packets / app support
    def save_packet(self, day: int, payload: dict):
        self._x("INSERT OR REPLACE INTO daily_packets VALUES(?,?,?)",
                (day, _now(), json.dumps(payload, ensure_ascii=False)))

    def get_packet(self, day: int) -> dict | None:
        r = self.conn.execute("SELECT payload FROM daily_packets WHERE day=?", (day,)).fetchone()
        return json.loads(r[0]) if r else None

    def delete_packet(self, day: int):
        self._x("DELETE FROM daily_packets WHERE day=?", (day,))

    def packet_days(self) -> set[int]:
        return {r["day"] for r in self._q("SELECT day FROM daily_packets")}

    def mark_complete(self, day: int, done: bool = True):
        if done:
            self._x("INSERT OR REPLACE INTO day_status VALUES(?,?)", (day, _now()))
        else:
            self._x("DELETE FROM day_status WHERE day=?", (day,))

    def is_complete(self, day: int) -> bool:
        return self.conn.execute("SELECT 1 FROM day_status WHERE day=?", (day,)).fetchone() is not None

    def completed_days(self) -> set[int]:
        return {r["day"] for r in self._q("SELECT day FROM day_status")}

    def streak(self, today_day: int) -> int:
        done, d, n = self.completed_days(), today_day, 0
        if d not in done:
            d -= 1                      # today not finished yet: don't break the streak
        while d >= 1 and d in done:
            n += 1
            d -= 1
        return n

    def attempts_for(self, qids: list[str]) -> dict:
        out: dict = {}
        if not qids:
            return out
        marks = ",".join("?" * len(qids))
        for r in self._q(f"SELECT id, qid, user_answer, is_correct FROM pyq_attempts WHERE qid IN ({marks}) "
                         "AND context IN ('app','drill') AND user_answer<>'' ORDER BY id", qids):
            out[r["qid"]] = dict(answer=r["user_answer"], correct=bool(r["is_correct"]), attempt_id=r["id"])
        return out

    def get_explain(self, key: str) -> str | None:
        r = self.conn.execute("SELECT md FROM explain_cache WHERE key=?", (key,)).fetchone()
        return r[0] if r else None

    def put_explain(self, key: str, md: str):
        self._x("INSERT OR REPLACE INTO explain_cache VALUES(?,?,?)", (key, md, _now()))

    def notes_path_for(self, source_file: str, chapter: str) -> str | None:
        r = self.conn.execute("SELECT notes_path FROM studied_log WHERE source_file=? AND chapter=? AND stage='notes' "
                              "AND notes_path<>'' ORDER BY id LIMIT 1", (source_file, chapter)).fetchone()
        return r[0] if r else None

    # ------------------------------------------------------------------ chapter reading & custom notes
    def mark_chapter_read(self, source_file: str, chapter: str, day: int, read: bool = True):
        if read:
            self._x("INSERT OR REPLACE INTO chapter_reads VALUES(?,?,?,?)", (source_file, chapter, day, _now()))
        else:
            self._x("DELETE FROM chapter_reads WHERE source_file=? AND chapter=?", (source_file, chapter))

    def read_chapters_set(self) -> set[tuple[str, str]]:
        return {(r["source_file"], r["chapter"]) for r in self._q("SELECT source_file, chapter FROM chapter_reads")}

    def save_custom_note(self, source_file: str, chapter: str, md: str):
        self._x("INSERT OR REPLACE INTO custom_notes VALUES(?,?,?,?)", (source_file, chapter, md, _now()))

    def get_custom_note(self, source_file: str, chapter: str) -> str | None:
        r = self.conn.execute("SELECT md FROM custom_notes WHERE source_file=? AND chapter=?",
                              (source_file, chapter)).fetchone()
        return r[0] if r else None

    def list_studied_notes(self) -> list[dict]:
        return self._q(
            "SELECT day, subject, subject_family, class_level, source_file, chapter, pages, notes_path "
            "FROM studied_log WHERE stage='notes' ORDER BY day ASC, id ASC"
        )

    def delete_all_packets(self):
        self._x("DELETE FROM daily_packets")
        self._x("DELETE FROM plan_days")

    # ------------------------------------------------------------------ bookmarks
    def set_bookmark(self, qid: str, bookmarked: bool = True):
        if bookmarked:
            self._x("INSERT OR REPLACE INTO bookmarks VALUES(?,?)", (qid, _now()))
        else:
            self._x("DELETE FROM bookmarks WHERE qid=?", (qid,))

    def bookmarked_qids(self) -> list[str]:
        return [r["qid"] for r in self._q("SELECT qid FROM bookmarks ORDER BY created_at DESC")]
