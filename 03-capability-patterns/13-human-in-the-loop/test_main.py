"""Exercise real LangGraph interrupts without an Ollama server."""
import unittest
from unittest.mock import patch

from langgraph.types import Command

from main import SAMPLE_DIFF, build_review_graph, main


class LangGraphReviewTests(unittest.TestCase):
    def setUp(self):
        self.calls = []
        self.config = {"configurable": {"thread_id": "test-review"}}
        self.graph = build_review_graph(self.draft)

    def draft(self, prompt, system):
        self.calls.append(prompt)
        return "Use percent / 100."

    def pause(self):
        result = self.graph.invoke({"diff": SAMPLE_DIFF}, self.config)
        self.assertEqual(result["status"], "pending")
        self.assertEqual(result["published_comment"], "")
        self.assertEqual(result["__interrupt__"][0].value["draft"], "Use percent / 100.")
        return result

    def test_approval_publishes_exact_draft_without_regenerating(self):
        pending = self.pause()
        result = self.graph.invoke(Command(resume="approve"), self.config)
        self.assertEqual(result["status"], "published")
        self.assertEqual(result["published_comment"], pending["draft"])
        self.assertEqual(len(self.calls), 1)

    def test_rejection_does_not_publish(self):
        self.pause()
        result = self.graph.invoke(Command(resume="reject"), self.config)
        self.assertEqual(result["status"], "rejected")
        self.assertEqual(result["published_comment"], "")
        self.assertEqual(len(self.calls), 1)

    def test_unrecognized_response_fails_closed(self):
        self.pause()
        result = self.graph.invoke(Command(resume={"approved": True}), self.config)
        self.assertEqual(result["status"], "rejected")
        self.assertEqual(result["published_comment"], "")

    def test_model_failure_never_reaches_approval(self):
        def fail(*args):
            raise RuntimeError("model unavailable")
        graph = build_review_graph(fail)
        with self.assertRaises(RuntimeError):
            graph.invoke({"diff": SAMPLE_DIFF}, self.config)
        self.assertFalse(graph.get_state(self.config).values.get("published_comment"))

    def test_empty_model_draft_never_reaches_approval(self):
        graph = build_review_graph(lambda *args: " ")
        with self.assertRaises(ValueError):
            graph.invoke({"diff": SAMPLE_DIFF}, self.config)
        self.assertFalse(graph.get_state(self.config).values.get("published_comment"))


class CliTests(unittest.TestCase):
    @patch("main.langgraph_demo")
    def test_default_runs_langgraph_interactively(self, demo):
        with patch("sys.argv", ["main.py"]):
            main()
        demo.assert_called_once()
        self.assertFalse(demo.call_args.args[1])

    @patch("main.langgraph_demo")
    def test_demo_runs_scripted_langgraph_decisions(self, demo):
        with patch("sys.argv", ["main.py", "--demo"]):
            main()
        demo.assert_called_once()
        self.assertTrue(demo.call_args.args[1])
