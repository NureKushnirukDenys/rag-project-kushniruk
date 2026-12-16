"""ЛБ-4: модульні тести детермінованих частин (без Ollama і без індексу).

Запуск:  python -m unittest tests.test_lab4 -v
"""
import unittest

from src.generation.contract import parse_citations, validate
from src.generation.prompt import REFUSAL_TEXT, build_messages
from src.retrieval.bm25 import BM25Index, tokenize
from src.retrieval.hybrid import rrf_fuse

CHUNKS = [
    {"chunk_id": f"{i}_chunk_0000", "doc_id": str(i), "chunk_index": 0, "text": t,
     "metadata": {"title": title, "url": ""}}
    for i, (title, t) in enumerate([
        ("Linux", "Linus Torvalds started the Linux kernel in 1991."),
        ("Alan Turing", "Alan Turing broke the Enigma code at Bletchley Park."),
        ("Computer", "A computer performs inputting, storing, outputting and processing."),
    ], start=1)
]
RETRIEVED = [{"chunk_id": c["chunk_id"], "title": c["metadata"]["title"], "text": c["text"]} for c in CHUNKS]


class TestRRF(unittest.TestCase):
    def test_formula_k60(self):
        dense = [{"chunk_id": "a"}, {"chunk_id": "b"}]
        bm25 = [{"chunk_id": "b"}, {"chunk_id": "c"}]
        fused = rrf_fuse({"dense": dense, "bm25": bm25}, k=60)
        self.assertEqual([h["chunk_id"] for h in fused], ["b", "a", "c"])
        self.assertAlmostEqual(fused[0]["score"], round(1 / 62 + 1 / 61, 6))
        self.assertEqual(fused[0]["ranks"], {"dense": 2, "bm25": 1})


class TestBM25(unittest.TestCase):
    def test_tokenize_drops_stopwords(self):
        self.assertEqual(tokenize("Who started the Linux kernel?"), ["started", "linux", "kernel"])

    def test_search_finds_exact_term(self):
        hits = BM25Index(CHUNKS).search("Enigma Bletchley", 2)
        self.assertEqual(hits[0]["chunk_id"], "2_chunk_0000")


class TestContract(unittest.TestCase):
    def test_parse(self):
        self.assertEqual(parse_citations("A [1]. B [2, 3][1]."), ([1, 2, 3], []))

    def test_valid_answer(self):
        r = validate("Torvalds started Linux in 1991 [1].", RETRIEVED)
        self.assertTrue(r.valid)
        self.assertEqual(r.cited_chunk_ids, ["1_chunk_0000"])

    def test_citation_outside_retrieved(self):
        r = validate("Turing broke Enigma [7].", RETRIEVED)
        self.assertFalse(r.valid)
        self.assertEqual(r.invalid_citations, ["[7]"])

    def test_unknown_chunk_id(self):
        r = validate("Turing broke Enigma (99_chunk_0001).", RETRIEVED)
        self.assertFalse(r.valid)

    def test_no_citations(self):
        self.assertFalse(validate("Torvalds started Linux in 1991.", RETRIEVED).valid)

    def test_refusal_is_valid(self):
        r = validate(REFUSAL_TEXT, RETRIEVED)
        self.assertTrue(r.valid and r.refused)

    def test_prompt_numbers_chunks(self):
        user = build_messages("q", RETRIEVED)[1]["content"]
        self.assertIn("[3] (title: Computer)", user)


if __name__ == "__main__":
    unittest.main()
