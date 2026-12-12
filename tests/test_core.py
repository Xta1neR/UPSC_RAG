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

        bad = "Fact two [NCERT-Class-11-Polity.pdf, p. 99] and [Fake.pdf, p. 1]."
        unv = study_engine.verify_citations(bad, hits)
        self.assertEqual(len(unv), 2)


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
