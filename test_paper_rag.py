"""Offline tests. No PDFs, weights, network or model service required."""
import sqlite3
import unittest

from paper_rag import DEMO, build, fuse, search, split_page


class RetrievalTests(unittest.TestCase):
    def setUp(self):
        self.db = sqlite3.connect(":memory:")
        self.addCleanup(self.db.close)
        build(self.db, DEMO)

    def test_context_has_condition(self):
        hit = search(self.db, "", ["采样间隔", "低功耗模式"], limit=1)[0]
        self.assertEqual((hit["file"], hit["page"], hit["chunk"]), ("study.pdf", 2, 2))
        self.assertIn("十秒", hit["text"])
        self.assertIn("室温", hit["previous"])

    def test_short_term(self):
        hit = search(self.db, "", ["室温"])[0]
        self.assertIsNone(hit["previous"])

    def test_unknown_term(self):
        self.assertEqual(search(self.db, "不存在的实验编号", []), [])

    def test_fts_metacharacters_are_literal(self):
        self.assertEqual(search(self.db, "", ['" OR "']), [])

    def test_fusion_is_rank_based(self):
        rows = fuse([1, 2, 3], [2, 4])
        self.assertEqual(rows[0][0], 2)
        self.assertAlmostEqual(rows[0][1], 1/14 + 0.8/13)
        self.assertAlmostEqual(dict((i, s) for i, s, _ in rows)[1], 1/13)

    def test_previous_never_crosses_page(self):
        with sqlite3.connect(":memory:") as db:
            self.addCleanup(db.close)
            build(db, [("doc", 1, "other page"), ("doc", 2, "test condition")])
            self.assertIsNone(search(db, "condition", [])[0]["previous"])

    def test_chunk_overlap(self):
        first, second = split_page("0123456789" * 80)
        self.assertEqual(first[-100:], second[:100])
        self.assertEqual(len(first) + len(second) - 100, 800)


if __name__ == "__main__":
    unittest.main()
