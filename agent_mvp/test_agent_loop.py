import json
import shutil
import tempfile
import unittest
from pathlib import Path

from agent_loop import AgentLoop


class AgentLoopTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(__file__).resolve().parent
        self.work = Path(tempfile.mkdtemp(prefix="agent-loop-test-"))
        self.artifacts = self.work / "artifacts"
        self.loop = AgentLoop(
            self.root / "fixture_repo",
            self.root / "benchmark.json",
            self.artifacts,
            min_improvement=0.01,
        )

    def tearDown(self):
        shutil.rmtree(self.work, ignore_errors=True)

    def test_accepts_correct_faster_candidate_and_keeps_audit_artifact(self):
        proposal = json.loads((self.root / "proposal.json").read_text(encoding="utf-8"))
        record = self.loop.run(proposal)
        self.assertTrue(record["accepted"])
        self.assertTrue(Path(record["candidate_dir"], "engine.py").exists())
        lines = (self.artifacts / "results.jsonl").read_text(encoding="utf-8").splitlines()
        self.assertEqual(len(lines), 1)
        self.assertTrue(json.loads(lines[0])["accepted"])

    def test_rejects_a_candidate_that_fails_correctness(self):
        proposal = {
            "hypothesis": "bad patch",
            "changes": [{"path": "engine.py", "old": "return sum(range(n))", "new": "return 0"}],
        }
        record = self.loop.run(proposal)
        self.assertFalse(record["accepted"])
        self.assertEqual(record["candidate"]["stage"], "correctness")


if __name__ == "__main__":
    unittest.main()
