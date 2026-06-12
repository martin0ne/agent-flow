"""Tests for agent-flow. Run from the repo root:  python3 -m unittest discover tests -v

The full-loop test drives agent.py with a deterministic mock LLM
(tests/mock_llm.py) — no API access needed.
"""

import os
import subprocess
import sys
import tempfile
import unittest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DOCS = os.path.join(REPO, "examples", "sample-docs")
sys.path.insert(0, REPO)

from agent import Tools  # noqa: E402
from retrieval import Index  # noqa: E402


class TestRetrieval(unittest.TestCase):
    def test_search_returns_provenance(self):
        idx = Index(DOCS)
        results = idx.search("invoice approval threshold", k=3)
        self.assertTrue(results, "expected at least one hit")
        files = {c["file"] for _, c in results}
        self.assertIn("invoicing-policy.md", files)
        for _, c in results:
            self.assertLessEqual(c["start"], c["end"])

    def test_no_matches_for_garbage(self):
        idx = Index(DOCS)
        self.assertEqual(idx.search("quantum blockchain zeppelin"), [])


class TestToolsSandbox(unittest.TestCase):
    def test_read_file_cannot_escape_corpus(self):
        tools = Tools(DOCS)
        self.assertIn("DENIED", tools.read_file("../../agent.py"))

    def test_read_file_inside_corpus(self):
        tools = Tools(DOCS)
        body = tools.read_file("invoicing-policy.md", start=1, end=5)
        self.assertIn("Invoicing Policy", body)


class TestFullLoopWithMockLLM(unittest.TestCase):
    def test_agent_produces_cited_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            env = dict(os.environ,
                       AGENTFLOW_LLM_CMD=f"{sys.executable} {os.path.join(REPO, 'tests', 'mock_llm.py')}",
                       MOCK_STATE=os.path.join(tmp, "state"))
            out = os.path.join(tmp, "report.md")
            proc = subprocess.run(
                [sys.executable, os.path.join(REPO, "agent.py"),
                 "--docs", DOCS, "--task", "What is the invoice approval process?",
                 "--out", out, "--trace", os.path.join(tmp, "trace.json")],
                capture_output=True, text=True, env=env, cwd=REPO, timeout=60)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            with open(out) as f:
                report = f.read()
            self.assertIn("## Sources", report)
            self.assertIn("delegation-matrix.md", report)


if __name__ == "__main__":
    unittest.main()
