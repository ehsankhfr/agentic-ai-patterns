"""Test real local Qdrant with deterministic embeddings and mock generation."""
import tempfile
import unittest
from pathlib import Path

from main import Chunk, Hit, NO_ANSWER, VectorIndex, answer, load_chunks


class RagTests(unittest.TestCase):
    def setUp(self):
        def embed(text):
            if "review" in text.lower():
                return [1.0, 0.0]
            return [0.0, 1.0]
        self.index = VectorIndex(embed)
        self.addCleanup(self.index.close)
        self.index.index([Chunk("review.md#chunk-1", "Review requires a human."),
                          Chunk("deploy.md#chunk-1", "Deploy after CI.")])

    def test_retrieval_uses_vector_similarity_and_source_metadata(self):
        hits = self.index.retrieve("review", top_k=1, min_score=0.5)
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0].source, "review.md#chunk-1")
        self.assertAlmostEqual(hits[0].score, 1.0)

    def test_threshold_excludes_irrelevant_passage(self):
        hits = self.index.retrieve("review", top_k=2, min_score=0.5)
        self.assertEqual(len(hits), 1)

    def test_query_dimension_mismatch_is_rejected(self):
        self.index.embed = lambda text: [1.0]
        with self.assertRaisesRegex(ValueError, "dimension"):
            self.index.retrieve("review")

    def test_empty_retrieval_does_not_call_model(self):
        def unexpected(*args):
            self.fail("Generation must not run without evidence")
        self.assertEqual(answer("question", [], unexpected), NO_ANSWER)

    def test_generation_receives_evidence_and_preserves_citation(self):
        hits = self.index.retrieve("review")
        def chat(prompt, system):
            self.assertIn("Review requires a human.", prompt)
            self.assertIn("review.md#chunk-1", prompt)
            self.assertIn("S1", prompt)
            self.assertIn("only", system)
            return "A human review is required. [S1]"
        self.assertEqual(answer("review?", hits, chat), "A human review is required. [S1]")

    def test_invalid_or_missing_source_ids_fail_closed(self):
        hits = [Hit("review.md#chunk-1", "Review requires a human.", 1.0)]
        for response in ("Unsupported answer", "False source [S99]", "Mixed [S1] [S2]"):
            with self.subTest(response=response):
                self.assertEqual(answer("review?", hits, lambda *args: response), NO_ANSWER)

    def test_chunk_sources_and_size(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "demo.md"
            path.write_text("one two three\n\nfour five", encoding="utf-8")
            chunks = load_chunks(Path(directory), max_words=2)
            self.assertEqual([chunk.source for chunk in chunks],
                             ["demo.md#chunk-1", "demo.md#chunk-2", "demo.md#chunk-3"])
            self.assertEqual([chunk.text for chunk in chunks], ["one two", "three", "four five"])
