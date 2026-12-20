import io
import os
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config
import planner
import retriever
import state_manager
import study_engine


class TestProviderKeyIsolation(unittest.TestCase):
    def test_switching_provider_does_not_leak_previous_key(self):
        with tempfile.TemporaryDirectory() as td:
            st = state_manager.StateManager(Path(td) / "state.sqlite")
            try:
                llm = study_engine.LLM(st)
                st.set_meta("llm_provider", "groq")
                st.set_meta("llm_api_key_groq", "gsk_test_123456")
                with patch.object(config, "MISTRAL_API_KEY", ""), patch.object(config, "GROQ_API_KEY", ""):
                    self.assertEqual(llm._key_for("groq"), "gsk_test_123456")
                    st.set_meta("llm_provider", "mistral")
                    self.assertEqual(llm._key_for("mistral"), "")
                    st.set_meta("llm_api_key_mistral", "mis_test_999")
                    self.assertEqual(llm._key_for("mistral"), "mis_test_999")
                    self.assertEqual(llm._key_for("groq"), "gsk_test_123456")
            finally:
                st.conn.close()


class TestStateAndExamScoring(unittest.TestCase):
    def test_exam_scoring_and_mistake_resolution(self):
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            st = state_manager.StateManager(td_p / "state.sqlite")
            db = retriever.ChunkDB(td_p / "corpus.sqlite")
            try:
                ret = retriever.HybridRetriever()
                ret.db = db
                eng = study_engine.StudyEngine(state=st, retriever=ret)
                content = {
                    "day": 15,
                    "block": 1,
                    "range": [1, 15],
                    "mcqs": [
                        {"id": "q1", "stem": "Q1", "options": {"a": "1", "b": "2", "c": "3", "d": "4"},
                         "answer": "a", "explanation": "", "subject": "Polity", "topic": "Preamble",
                         "source_file": "polity.pdf", "page": 1, "origin": "prelims_pyq"},
                        {"id": "q2", "stem": "Q2", "options": {"a": "1", "b": "2", "c": "3", "d": "4"},
                         "answer": "b", "explanation": "", "subject": "Polity", "topic": "Preamble",
                         "source_file": "polity.pdf", "page": 2, "origin": "prelims_pyq"},
                    ],
                    "mains": [],
                    "weak_targeted": [],
                }
                eid = st.save_exam(1, 15, content)
                with patch.object(config, "EXPORT_DIR", td_p):
                    (td_p / "exams").mkdir(exist_ok=True)
                    report = eng.score_exam(eid, {1: "a", 2: "c"})
                self.assertIn("Topic-Wise Mastery", report)
                ex = st.get_exam(eid)
                self.assertAlmostEqual(ex["score"], 2.0 - (2.0 / 3.0), places=2)
                self.assertEqual(len(st.mistakes(unresolved_only=True)), 1)
                # Re-attempting q2 correctly resolves the mistake
                st.record_attempt(day=16, context="app", qid="q2", doc_type="prelims_pyq",
                                  subject="Polity", topic="Preamble", source_file="polity.pdf",
                                  page=2, user_answer="b", correct_answer="b")
                self.assertEqual(len(st.mistakes(unresolved_only=True)), 0)
            finally:
                st.conn.close()
                db.conn.close()


class TestServerValidationAndAuth(unittest.TestCase):
    def setUp(self):
        self.td = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.td_p = Path(self.td.name)
        import server
        from fastapi.testclient import TestClient

        self.server = server
        self._orig_pin = config.APP_PIN
        self._orig_admin = config.ADMIN_TOKEN
        self._orig_secret = server._SECRET
        self._orig_engine = server._engine

        config.APP_PIN = "auditpin"
        config.ADMIN_TOKEN = "auditadmin"
        import hashlib
        server._SECRET = hashlib.sha256((config.APP_PIN + "|upsc-session-v1").encode()).digest()

        st = state_manager.StateManager(self.td_p / "state.sqlite")
        db = retriever.ChunkDB(self.td_p / "corpus.sqlite")
        ret = retriever.HybridRetriever()
        ret.db = db
        self.st = st
        self.db = db
        server._engine = study_engine.StudyEngine(state=st, retriever=ret)
        self.tc = TestClient(server.app)

        r = self.tc.post("/api/login", json={"pin": "auditpin"})
        self.assertEqual(r.status_code, 200)
        self.hdr = {"X-Token": r.json()["token"]}

    def tearDown(self):
        self.st.conn.close()
        self.db.conn.close()
        config.APP_PIN = self._orig_pin
        config.ADMIN_TOKEN = self._orig_admin
        self.server._SECRET = self._orig_secret
        self.server._engine = self._orig_engine
        self.td.cleanup()

    def test_validation_returns_400_instead_of_500(self):
        self.assertEqual(self.tc.post("/api/explain", json={}, headers=self.hdr).status_code, 400)
        self.assertEqual(self.tc.post("/api/complete", json={}, headers=self.hdr).status_code, 400)
        self.assertEqual(self.tc.post("/api/regenerate", json={"day": "abc"}, headers=self.hdr).status_code, 400)
        self.assertEqual(self.tc.post("/api/shift", json={"delta": "xyz"}, headers=self.hdr).status_code, 400)
        self.assertEqual(self.tc.post("/api/more_mcqs", json={}, headers=self.hdr).status_code, 400)
        self.assertEqual(
            self.tc.post("/api/submit", json={"kind": "dpp", "ref": "notanint", "text": "ans"}, headers=self.hdr).status_code,
            400,
        )
        self.assertEqual(
            self.tc.post("/api/exam/1/submit", json={"answers": {"bad": "a"}}, headers=self.hdr).status_code,
            400,
        )

    def test_admin_upload_rejects_bad_zip(self):
        r = self.tc.post("/api/admin/upload", content=b"not a zip", headers={"X-Admin": "auditadmin"})
        self.assertEqual(r.status_code, 400)
        r2 = self.tc.post("/api/admin/upload", content=b"not a zip", headers={"X-Admin": "wrong"})
        self.assertEqual(r2.status_code, 403)

    def test_settings_provider_switch_clears_legacy_key(self):
        r1 = self.tc.post("/api/settings", json={"provider": "groq", "api_key": "gsk_123"}, headers=self.hdr)
        self.assertEqual(r1.status_code, 200)
        r2 = self.tc.post("/api/settings", json={"provider": "mistral", "api_key": "__KEEP__"}, headers=self.hdr)
        self.assertEqual(r2.status_code, 200)
        with patch.object(config, "MISTRAL_API_KEY", ""):
            gs = self.tc.get("/api/settings", headers=self.hdr).json()
            self.assertEqual(gs["provider"], "mistral")
            self.assertFalse(gs["has_key"])

    def test_default_models_and_settings_test_no_fallback_masking(self):
        self.assertEqual(config._DEFAULT_MODEL["gemini"], "gemini-flash-lite-latest")
        self.assertEqual(config._DEFAULT_MODEL["groq"], "qwen/qwen3.8-27b")
        self.tc.post("/api/settings", json={"provider": "gemini", "api_key": "__KEEP__"}, headers=self.hdr)
        with patch.object(config, "GEMINI_API_KEY", ""), patch.object(config, "MISTRAL_API_KEY", "mis_fallback"):
            r = self.tc.post("/api/settings/test", headers=self.hdr)
            self.assertEqual(r.status_code, 200)
            self.assertFalse(r.json()["ok"])
            self.assertIn("gemini", r.json()["msg"].lower())

        class _FakeResp:
            ok = False
            status_code = 400
            reason = "Bad Request"
            text = '{"error":{"message":"API key not valid"}}'
            def json(self):
                return {"error": {"message": "API key not valid"}}

        self.tc.post("/api/settings", json={"provider": "gemini", "model": "gemini-2.5-flash-lite", "api_key": "bad_key"}, headers=self.hdr)
        with patch("requests.post", return_value=_FakeResp()):
            r = self.tc.post("/api/settings/test", headers=self.hdr)
            self.assertEqual(r.status_code, 200)
            self.assertFalse(r.json()["ok"])
            self.assertIn("API key not valid", r.json()["msg"])

    def test_pyq_bank_filters_and_mistake_review(self):
        self.db.add_many([
            {
                "id": "pq1",
                "text": "Q1. Which article guarantees Right to Equality?\n(a) Article 14\n(b) Article 19\n(c) Article 21\n(d) Article 32\nAns: (a)\nExplanation: Article 14.",
                "meta": {
                    "doc_type": "prelims_pyq", "subject": "Polity", "subject_family": "Polity",
                    "class_level": 0, "source_file": "polity_pyq.pdf", "source_path": "/tmp/polity_pyq.pdf",
                    "chapter_or_topic": "Fundamental Rights", "page_start": 1, "page_end": 1, "is_content": 1,
                },
            },
            {
                "id": "pq2",
                "text": "Q2. Harappa is located on which river?\n(a) Ganga\n(b) Ravi\n(c) Yamuna\n(d) Narmada\nAns: (b)\nExplanation: River Ravi.",
                "meta": {
                    "doc_type": "prelims_pyq", "subject": "Ancient History", "subject_family": "History",
                    "class_level": 0, "source_file": "history_pyq.pdf", "source_path": "/tmp/history_pyq.pdf",
                    "chapter_or_topic": "Indus & Vedic", "page_start": 2, "page_end": 2, "is_content": 1,
                },
            },
        ])
        f = self.tc.get("/api/pyqs/filters", headers=self.hdr).json()
        self.assertEqual(f["total"], 2)
        self.assertEqual(f["unseen"], 2)
        self.assertEqual(f["unresolved_mistakes"], 0)

        # Filter by subject
        b1 = self.tc.get("/api/pyqs/bank?subject=Polity&mode=unseen", headers=self.hdr).json()
        self.assertEqual(b1["total"], 1)
        self.assertEqual(b1["mcqs"][0]["id"], "pq1")

        # Answer pq1 wrongly -> appears in mistake review
        ans_wrong = self.tc.post("/api/answer", json={"qid": "pq1", "answer": "c", "day": 1}, headers=self.hdr).json()
        self.assertFalse(ans_wrong["correct"])
        f2 = self.tc.get("/api/pyqs/filters", headers=self.hdr).json()
        self.assertEqual(f2["unresolved_mistakes"], 1)
        bm = self.tc.get("/api/pyqs/bank?mode=mistakes", headers=self.hdr).json()
        self.assertEqual(bm["total"], 1)
        self.assertEqual(bm["mcqs"][0]["id"], "pq1")

        # Re-attempt pq1 correctly -> resolves mistake and schedules 3-day spaced review
        ans_ok = self.tc.post("/api/answer", json={"qid": "pq1", "answer": "a", "day": 1}, headers=self.hdr).json()
        self.assertTrue(ans_ok["correct"])
        bm2 = self.tc.get("/api/pyqs/bank?mode=mistakes", headers=self.hdr).json()
        self.assertEqual(bm2["total"], 0)
        mk = self.tc.get("/api/mistakes?unresolved_only=false", headers=self.hdr).json()
        self.assertEqual(mk["open_count"], 0)
        self.assertEqual(mk["mistakes"][0]["review_stage"], 1)
        self.assertTrue(bool(mk["mistakes"][0]["next_review_at"]))

        # Invalid mode returns 400
        self.assertEqual(self.tc.get("/api/pyqs/bank?mode=bookmarked", headers=self.hdr).status_code, 400)

        # Bookmark pq2 -> appears in filters & bookmarks mode
        self.assertEqual(self.tc.post("/api/pyqs/bookmark", json={}, headers=self.hdr).status_code, 400)
        bmk = self.tc.post("/api/pyqs/bookmark", json={"qid": "pq2", "bookmarked": True}, headers=self.hdr).json()
        self.assertTrue(bmk["bookmarked"])
        f3 = self.tc.get("/api/pyqs/filters", headers=self.hdr).json()
        self.assertEqual(f3["bookmarked"], 1)
        bb = self.tc.get("/api/pyqs/bank?mode=bookmarks", headers=self.hdr).json()
        self.assertEqual(bb["total"], 1)
        self.assertEqual(bb["mcqs"][0]["id"], "pq2")
        # Remove bookmark
        self.tc.post("/api/pyqs/bookmark", json={"qid": "pq2", "bookmarked": False}, headers=self.hdr)
        self.assertEqual(self.tc.get("/api/pyqs/bank?mode=bookmarks", headers=self.hdr).json()["total"], 0)

        # Settings exposes pin_required
        st = self.tc.get("/api/settings", headers=self.hdr).json()
        self.assertTrue(st["pin_required"])

    def test_vector_backend_autodetect_and_rate_limit_pruning(self):
        with patch.dict(os.environ, {"UPSC_VECTORS": "", "UPSC_CLOUD": "1"}):
            self.assertEqual(config._default_vector_backend(), "numpy")
        with patch.dict(os.environ, {"UPSC_VECTORS": "chroma", "UPSC_CLOUD": "1"}):
            self.assertEqual(config._default_vector_backend(), "chroma")
        with patch.dict(os.environ, {"UPSC_VECTORS": "", "UPSC_CLOUD": ""}), \
             patch("importlib.util.find_spec", return_value=None):
            self.assertEqual(config._default_vector_backend(), "numpy")

        store = {"1.1.1.1": [100.0], "2.2.2.2": [200.0], "3.3.3.3": [300.0]}
        self.server._prune_window(store, cutoff=250.0, max_keys=2)
        self.assertEqual(list(store.keys()), ["3.3.3.3"])

    def test_plan_returns_all_chapters_per_day_not_truncated(self):
        self.db.add_many([
            {
                "id": f"nc_p{i}",
                "text": f"Chapter {i} content about Indian Constitution and Polity.",
                "meta": {
                    "doc_type": "ncert", "subject": "Polity", "subject_family": "Polity",
                    "class_level": 11, "source_file": "polity_11.pdf", "source_path": "/tmp/polity_11.pdf",
                    "chapter_or_topic": f"Chapter {i}", "page_start": i, "page_end": i, "is_content": 1,
                },
            }
            for i in range(1, 6)
        ])
        self.tc.post("/api/plan/rebuild", headers=self.hdr)
        plan = self.tc.get("/api/plan", headers=self.hdr).json()
        all_titles = [t for r in plan["rows"] for t in r["titles"]]
        self.assertEqual(len(all_titles), 5)
        self.assertIn("Class 11 - Polity - Chapter 01", all_titles)

    def test_freellm_provider_and_gemini_fallback_on_connection_error(self):
        import requests
        r = self.tc.post("/api/settings", json={
            "provider": "freellm",
            "model": "auto",
            "freellm_url": "http://127.0.0.1:4000/v1",
            "api_key": "__KEEP__",
        }, headers=self.hdr)
        self.assertEqual(r.status_code, 200)
        st = self.tc.get("/api/settings", headers=self.hdr).json()
        self.assertEqual(st["provider"], "freellm")
        self.assertEqual(st["freellm_url"], "http://127.0.0.1:4000/v1")

        # When freellm raises ConnectionError, LLM.complete() immediately falls back to gemini
        llm = self.server._engine.llm
        calls = []

        class _OkGeminiResp:
            ok = True
            status_code = 200
            def json(self):
                return {"candidates": [{"content": {"parts": [{"text": "OK_FROM_GEMINI"}]}}]}

        def fake_post(url, **kwargs):
            calls.append(url)
            if "127.0.0.1:4000" in url:
                raise requests.ConnectionError("FreeLLM not running")
            return _OkGeminiResp()

        with patch.object(config, "FALLBACK_LLM_PROVIDER", "gemini"), \
             patch.object(config, "GEMINI_API_KEY", "gem_test_key"), \
             patch("requests.post", side_effect=fake_post):
            out = llm.complete("Reply OK", max_tokens=10, temperature=0.0)
            self.assertEqual(out, "OK_FROM_GEMINI")
            self.assertEqual(len(calls), 2)
            self.assertIn("127.0.0.1:4000", calls[0])
            self.assertIn("generativelanguage.googleapis.com", calls[1])

    def test_clean_output_strips_thinking_and_rejects_poisoned_cache(self):
        clean = study_engine.LLM._clean_output("<think>internal</think>\n**Correct Answer:** (a) - Yes.")
        self.assertEqual(clean, "**Correct Answer:** (a) - Yes.")

        clean2 = study_engine.LLM._clean_output(
            "Here's a thinking process:\n1. Read question.\n**Correct Answer:** (b) - Fact."
        )
        self.assertEqual(clean2, "**Correct Answer:** (b) - Fact.")

        with self.assertRaises(ValueError):
            study_engine.LLM._clean_output("Here's a thinking process:\n1. We need to produce...")
        with self.assertRaises(ValueError):
            study_engine.LLM._clean_output('We need to answer: "How does DPSP connect to Fundamental Rights?"')

        self.assertFalse(self.server._is_valid_cached_md("Here's a thinking process:\nWe need to", "q"))
        self.assertFalse(self.server._is_valid_cached_md("Too short", "q"))
        self.assertTrue(self.server._is_valid_cached_md("**Correct Answer:** (a) - Solid explanation with citations.", "q"))
        self.assertTrue(self.server._is_valid_cached_md("**Introduction**\nGood structure and dimensions.", "sk"))

    def test_ncert_library_and_ondemand_notes(self):
        self.db.add_many([
            {
                "id": "nc1",
                "text": "The Preamble declares India to be a Sovereign, Socialist, Secular, Democratic Republic.",
                "meta": {
                    "doc_type": "ncert", "subject": "Polity", "subject_family": "Polity",
                    "class_level": 11, "source_file": "polity_11.pdf", "source_path": "/tmp/polity_11.pdf",
                    "chapter_or_topic": "Constitution: Why and How?", "page_start": 5, "page_end": 6, "is_content": 1,
                },
            },
        ])
        lib = self.tc.get("/api/chapters", headers=self.hdr).json()
        self.assertEqual(lib["total"], 1)
        self.assertEqual(lib["chapters"][0]["chapter"], "Constitution: Why and How?")
        self.assertFalse(lib["chapters"][0]["read"])
        self.assertFalse(lib["chapters"][0]["has_notes"])

        # Filter by query
        lib_q = self.tc.get("/api/chapters?q=Constitution", headers=self.hdr).json()
        self.assertEqual(len(lib_q["chapters"]), 1)
        lib_empty = self.tc.get("/api/chapters?q=Nonexistent", headers=self.hdr).json()
        self.assertEqual(len(lib_empty["chapters"]), 0)

        # Generate on-demand notes (in temp EXPORT_DIR, offline/RAG-only)
        with patch.object(config, "EXPORT_DIR", self.td_p), \
             patch.object(self.server._engine.llm, "_provider_available", return_value=False):
            r = self.tc.post("/api/chapter/notes", json={
                "source_file": "polity_11.pdf", "chapter": "Constitution: Why and How?"
            }, headers=self.hdr)
            self.assertEqual(r.status_code, 200)
            self.assertIn("Constitution: Why and How?", r.json()["md"])

        lib2 = self.tc.get("/api/chapters", headers=self.hdr).json()
        self.assertTrue(lib2["chapters"][0]["has_notes"])

        # Missing chapter returns 404; missing body returns 400
        self.assertEqual(self.tc.post("/api/chapter/notes", json={}, headers=self.hdr).status_code, 400)
        self.assertEqual(
            self.tc.post("/api/chapter/notes", json={"source_file": "x.pdf", "chapter": "Missing"}, headers=self.hdr).status_code,
            404,
        )


if __name__ == "__main__":
    unittest.main()
