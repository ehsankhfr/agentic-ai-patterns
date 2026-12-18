"""Test real local Qdrant with deterministic embeddings and mock generation."""
import io
import os
import tempfile
import unittest
from pathlib import Path
from contextlib import redirect_stderr, redirect_stdout
from types import SimpleNamespace
from unittest.mock import patch

from qdrant_client import QdrantClient, models

from main import (Chunk, Hit, NO_ANSWER, RagPolicy, VectorIndex, answer, connect_qdrant,
                  load_chunks, main)


class RagTests(unittest.TestCase):
    def setUp(self):
        def embed(text):
            if "review" in text.lower():
                return [1.0, 0.0]
            return [0.0, 1.0]
        self.index = VectorIndex(embed, QdrantClient(":memory:"))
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

    def test_policy_rejects_evidence_below_policy_threshold(self):
        policy = RagPolicy(min_score=0.8)
        hit = Hit("review.md#chunk-1", "Review requires a human.", 0.6)

        def unexpected(*args):
            self.fail("Generation must not run below the policy threshold")

        self.assertEqual(answer("review?", [hit], unexpected, policy), NO_ANSWER)

    def test_policy_rejects_invalid_configuration(self):
        with self.assertRaisesRegex(ValueError, "max_chunk_words"):
            RagPolicy(max_chunk_words=0)
        with self.assertRaisesRegex(ValueError, "top_k"):
            RagPolicy(top_k=0)
        with self.assertRaisesRegex(ValueError, "min_score"):
            RagPolicy(min_score=2.0)

    def test_chunk_sources_and_size(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "demo.md"
            path.write_text("one two three\n\nfour five", encoding="utf-8")
            chunks = load_chunks(Path(directory), max_words=2)
            self.assertEqual([chunk.source for chunk in chunks],
                             ["demo.md#chunk-1", "demo.md#chunk-2", "demo.md#chunk-3"])
            self.assertEqual([chunk.text for chunk in chunks], ["one two", "three", "four five"])


class LocalQdrantTests(unittest.TestCase):
    def test_same_corpus_can_be_indexed_again_without_duplicates(self):
        chunks = [Chunk("policy.md#chunk-1", "A human review is required.")]
        with tempfile.TemporaryDirectory() as directory:
            first = VectorIndex(lambda _: [1.0, 0.0], QdrantClient(path=directory))
            try:
                first.index(chunks)
                name = first.collection_name
            finally:
                first.close()

            second = VectorIndex(lambda _: [1.0, 0.0], QdrantClient(path=directory))
            try:
                second.index(chunks)
                self.assertEqual(second.collection_name, name)
                self.assertEqual(second.db.count(name, exact=True).count, 1)
                self.assertEqual(second.retrieve("review")[0].source, chunks[0].source)
            finally:
                second.close()

    def test_changed_corpus_does_not_delete_or_search_old_collections(self):
        db = QdrantClient(":memory:")
        self.addCleanup(db.close)
        db.create_collection("unrelated", vectors_config=models.VectorParams(
            size=2, distance=models.Distance.COSINE))
        first = VectorIndex(lambda _: [1.0, 0.0], db, "example")
        first.index([Chunk("old.md", "Old policy")])
        second = VectorIndex(lambda _: [1.0, 0.0], db, "example")
        second.index([Chunk("new.md", "New policy")])
        self.assertNotEqual(first.collection_name, second.collection_name)
        self.assertTrue(second.collection_name.startswith("example_"))
        self.assertTrue(db.collection_exists(first.collection_name))
        self.assertTrue(db.collection_exists("unrelated"))
        self.assertEqual([hit.source for hit in second.retrieve("policy")], ["new.md"])

    def test_incompatible_existing_collection_is_not_overwritten(self):
        db = QdrantClient(":memory:")
        self.addCleanup(db.close)
        chunks = [Chunk("policy.md", "Policy")]
        first = VectorIndex(lambda _: [1.0, 0.0], db)
        first.index(chunks)
        name = first.collection_name
        db.delete_collection(name)
        db.create_collection(name, vectors_config=models.VectorParams(
            size=3, distance=models.Distance.COSINE))
        second = VectorIndex(lambda _: [1.0, 0.0], db)
        with self.assertRaisesRegex(ValueError, "incompatible"):
            second.index(chunks)
        self.assertEqual(db.get_collection(name).config.params.vectors.size, 3)

    @patch("main.QdrantClient")
    def test_connect_uses_http_settings_and_probes_server(self, client_cls):
        db = connect_qdrant("http://127.0.0.1:6333", "example-key")
        client_cls.assert_called_once_with(url="http://127.0.0.1:6333",
                                          api_key="example-key", timeout=10)
        db.get_collections.assert_called_once_with()

    @patch("main.QdrantClient")
    def test_connection_failure_closes_client(self, client_cls):
        client_cls.return_value.get_collections.side_effect = RuntimeError("offline")
        with self.assertRaises(RuntimeError):
            connect_qdrant("http://127.0.0.1:6333")
        client_cls.return_value.close.assert_called_once_with()

    @patch("main.load_dotenv")
    @patch("main.connect_qdrant", side_effect=RuntimeError("offline"))
    def test_cli_default_reports_how_to_start_qdrant(self, connect, load_env):
        with patch.dict(os.environ, {}, clear=True), patch("sys.argv", ["main.py"]):
            stderr = io.StringIO()
            with redirect_stderr(stderr), self.assertRaises(SystemExit) as exc:
                main()
        self.assertEqual(exc.exception.code, 1)
        self.assertIn("docker compose", stderr.getvalue())
        connect.assert_called_once_with("http://127.0.0.1:6333", None)

    @patch("main.load_dotenv")
    @patch("main.connect_qdrant", side_effect=RuntimeError("offline"))
    def test_environment_and_cli_overrides(self, connect, load_env):
        env = {"QDRANT_URL": "http://127.0.0.1:7333", "QDRANT_API_KEY": "key"}
        args = ["main.py", "--qdrant-url", "http://127.0.0.1:8333"]
        with patch.dict(os.environ, env, clear=True), patch("sys.argv", args):
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                main()
        connect.assert_called_once_with("http://127.0.0.1:8333", "key")


    @patch("main.load_dotenv")
    @patch("openai.OpenAI")
    @patch("main.connect_qdrant")
    def test_cli_uses_configured_collection_and_one_grounded_workflow(
            self, connect, openai_cls, load_env):
        # Inject real embedded Qdrant in place of the HTTP server, while
        # exercising the main entry point and both mocked Ollama calls.
        db = QdrantClient(":memory:")
        connect.return_value = db
        client = openai_cls.return_value.__enter__.return_value
        client.embeddings.create.return_value = SimpleNamespace(
            data=[SimpleNamespace(embedding=[1.0, 0.0])])
        client.chat.completions.create.return_value = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="Human review. [S1]"))])
        env = {"QDRANT_URL": "http://127.0.0.1:7333", "QDRANT_COLLECTION": "my_demo"}
        with patch.dict(os.environ, env, clear=True), patch("sys.argv", ["main.py"]):
            stdout = io.StringIO()
            with redirect_stdout(stdout):
                main()
        connect.assert_called_once_with("http://127.0.0.1:7333", None)
        self.assertIn("collection my_demo_", stdout.getvalue())
        self.assertIn("Answer: Human review. [S1]", stdout.getvalue())
        self.assertGreater(client.embeddings.create.call_count, 1)
        client.chat.completions.create.assert_called_once()
