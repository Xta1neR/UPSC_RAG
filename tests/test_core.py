import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config
import planner
import pyq_parse
import retriever
import study_engine


class TestPYQParse(unittest.TestCase):
    def test_parse_standard_mcq(self):
        raw = (
            "Q17. Consider the following statements:\n"
            "(a) First option\n"
            "(b) Second option\n"
            "(c) Third option\n"
            "(d) Fourth option\n"
            "Ans: (b)\n"
            "Explanation: Because B is correct."
        )
        p = pyq_parse.parse_question_text(raw)
        self.assertIsNotNone(p)
        self.assertEqual(p["answer"], "b")
        self.assertEqual(set(p["options"].keys()), {"a", "b", "c", "d"})
        self.assertIn("B is correct", p["explanation"])

    def test_footer_stripped_from_explanation_and_mains_watermark(self):
        raw = (
            "Q5. Consider the following:\n"
            "(a) A\n(b) B\n(c) C\n(d) D\n"
            "Ans: (c) UPSC 2026 Indian Polity › Political Theory & Concepts"
        )
        p = pyq_parse.parse_question_text(raw)
        self.assertIsNotNone(p)
        self.assertEqual(p["answer"], "c")
        self.assertEqual(p["explanation"], "")

        hit = retriever.Hit(
            id="m1",
            text="Q1. Critically examine the role of Governor. UnlockIAS | www.unlockias.in/upsc-mains-pyq/gs-paper-2 2016 GS-II 12.5M · 200W",
            meta={"source_file": "gs2.pdf", "page_start": 1, "gs_paper": 2, "year": 2016, "chapter_or_topic": "Polity"},
        )
        mq = study_engine.parse_mains(hit)
        self.assertNotIn("UnlockIAS", mq.text)
        bd = study_engine.directive_breakdown(mq.text)
        self.assertNotIn("UnlockIAS", bd)
        self.assertNotIn("Sub-parts to cover: 2", bd)

    def test_extract_key_blocks(self):
        lines = [
            "Answer Key",
            "1-a 2-b 3-c 4-d 5-a",
            "6-b 7-c 8-d",
            "Next question starts here",
        ]
        blocks = pyq_parse.extract_key_blocks(lines)
        self.assertEqual(len(blocks), 1)
        self.assertEqual(blocks[0][0][1], "a")
        self.assertEqual(blocks[0][0][8], "d")

    def test_split_questions_does_not_split_match_list_items(self):
        import ingest
        text = (
            "Q1. Match List-I with List-II and select the correct answer:\n"
            "List I (Temple)   List II (State)\n"
            "A. Vidyashankara temple\n"
            "1. Andhra Pradesh\n"
            "B. Rajarani temple\n"
            "2. Karnataka\n"
            "C. Kandariya Mahadeo\n"
            "3. Madhya Pradesh\n"
            "D. Bhimesvara temple\n"
            "4. Odisha\n"
            "(a) A-2, B-4, C-3, D-1\n"
            "(b) A-1, B-2, C-3, D-4\n"
            "(c) A-2, B-3, C-4, D-1\n"
            "(d) A-4, B-3, C-2, D-1\n"
            "Ans: (a)\n"
            "Q2. Next question stem here?\n"
            "(a) One\n(b) Two\n(c) Three\n(d) Four\nAns: (b)\n"
        )
        items = ingest.split_questions(text, [(0, 1)], mains=False)
        self.assertEqual(len(items), 2)
        self.assertEqual(items[0]["q_no"], 1)
        self.assertEqual(items[1]["q_no"], 2)
        p1 = pyq_parse.parse_question_text(items[0]["text"])
        self.assertIsNotNone(p1)
        self.assertEqual(p1["answer"], "a")


class TestRetrieverAndAcronyms(unittest.TestCase):
    def test_expand_query_tokens(self):
        toks = retriever.expand_query_tokens("What is DPSP and CAG?")
        self.assertIn("dpsp", toks)
        self.assertIn("directive", toks)
        self.assertIn("comptroller", toks)

    def test_hybrid_bm25_with_acronym_in_temp_db(self):
        with tempfile.TemporaryDirectory() as td:
            db_path = Path(td) / "corpus.sqlite"
            db = retriever.ChunkDB(db_path)
            try:
                base_meta = {
                    "doc_type": "ncert",
                    "subject": "Polity",
                    "subject_family": "Polity",
                    "class_level": 11,
                    "source_file": "polity.pdf",
                    "source_path": "/tmp/polity.pdf",
                    "chapter_or_topic": "Rights and Duties",
                    "page_start": 40,
                    "page_end": 41,
                    "is_content": 1,
                }
                db.add_many([
                    {"id": "c1", "text": "The Directive Principles of State Policy are in Part IV of the Constitution.", "meta": base_meta},
                    {"id": "c2", "text": "Monsoon winds bring seasonal rainfall across the Indian subcontinent.", "meta": base_meta},
                    {"id": "c3", "text": "Harappan seals were made of steatite and depicted animal motifs.", "meta": base_meta},
                ])
                ret = retriever.HybridRetriever()
                ret.db = db
                hits = ret.search("DPSP", k=3)
                self.assertGreaterEqual(len(hits), 1)
                self.assertEqual(hits[0].id, "c1")
            finally:
                db.conn.close()


class TestPlanner(unittest.TestCase):
    def test_day_kind(self):
        self.assertEqual(planner.day_kind(1), "study")
        self.assertEqual(planner.day_kind(7), "dpp")
        self.assertEqual(planner.day_kind(14), "study")   # avoids back-to-back DPP -> Day 15 Exam
        self.assertEqual(planner.day_kind(15), "exam")
        self.assertEqual(planner.day_kind(75), "exam")
        self.assertEqual(planner.day_kind(76), "revision")


class TestCitationVerification(unittest.TestCase):
    def test_verify_citations(self):
        hits = [
            retriever.Hit(
                id="h1",
                text="Sample text",
                meta={"source_file": "NCERT-Class-11-Polity.pdf", "page_start": 10, "page_end": 12},
            )
        ]
        good = "Fact one [NCERT-Class-11-Polity.pdf, p. 11]."
        self.assertEqual(study_engine.verify_citations(good, hits), [])

        # Multi-citation brackets (comma and semicolon)
        hits2 = hits + [
            retriever.Hit(id="h2", text="Art", meta={"source_file": "b.pdf", "page_start": 5, "page_end": 5})
        ]
        multi = "Combined [NCERT-Class-11-Polity.pdf, p. 11, b.pdf, p. 5] and [NCERT-Class-11-Polity.pdf, p. 10; b.pdf, p. 5]."
        self.assertEqual(study_engine.verify_citations(multi, hits2), [])

        bad = "Fact two [NCERT-Class-11-Polity.pdf, p. 99] and [Fake.pdf, p. 1]."
        unv = study_engine.verify_citations(bad, hits)
        self.assertEqual(len(unv), 2)

        # Callout noise filtering
        sec_hits = [
            retriever.Hit(id="s1", text="t", meta={"section": "READ A CARTOON"}),
            retriever.Hit(id="s2", text="t", meta={"section": "Source A"}),
            retriever.Hit(id="s3", text="t", meta={"section": "1.1 Fundamental Rights"}),
        ]
        self.assertEqual(study_engine._clean_sections(sec_hits), ["1.1 Fundamental Rights"])


class TestServerRoutes(unittest.TestCase):
    def test_ping_and_auth(self):
        import server
        from fastapi.testclient import TestClient

        tc = TestClient(server.app)
        r = tc.get("/api/ping")
        self.assertEqual(r.status_code, 200)
        self.assertIn("pin_required", r.json())


if __name__ == "__main__":
    unittest.main()
