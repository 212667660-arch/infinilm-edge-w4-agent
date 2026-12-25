import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

import qwen_agent


def samples(speed, seed):
    def rows(value):
        return {m: [value] * 9 for m in ("1", "16", "128")}
    return dict(exact=True, baseline_us=rows(100), candidate_us=rows(speed), seed=seed)


class QwenAgentTest(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.out = Path(work.name)
        self.proposal = '{"block":2048,"num_warps":8}'

    def test_feedback_patch_and_recheck(self):
        generate = Mock(side_effect=[self.proposal, '{"block":512,"num_warps":2}'])
        evaluate = Mock(side_effect=[samples(110, 1), samples(86, 2), samples(89, 3)])
        original = qwen_agent.SOURCE.read_bytes()
        report = qwen_agent.run(generate, evaluate, "measured context", self.out)
        prompt = generate.call_args_list[1].args[0]
        self.assertIn("row_regression", prompt)
        self.assertIn("candidate_median_us", prompt)
        self.assertEqual([c.args[1] for c in evaluate.call_args_list], [2048, 512, 512])
        path = evaluate.call_args.args[0]
        self.assertIn("num_warps=2", path.with_suffix(".diff").read_text())
        self.assertEqual(report["winner"], path.stem)
        self.assertEqual(report["final"]["seed"], 3)
        self.assertEqual(report, json.loads((self.out / "result.json").read_text()))
        self.assertEqual(qwen_agent.SOURCE.read_bytes(), original)

    def test_model_cannot_send_code_or_override_evidence(self):
        replies = ['{"block":1024,"num_warps":true}', '{"block":512,"num_warps":2,"path":"x"}',
                   '{"block":512,"num_warps":4,"num_warps":8}', '{"block":123,"num_warps":2}',
                   '{"block":512,"num_warps":2,"accepted":true}', "run this\n" + self.proposal,
                   self.proposal, self.proposal]
        evaluate = Mock(return_value=dict(samples(90, 1), exact=False, accepted=True))
        report = qwen_agent.run(Mock(side_effect=replies), evaluate, "", self.out, len(replies))
        evaluate.assert_called_once()
        self.assertEqual(report["winner"], "triton_1024")
        self.assertIsNone(report["final"])
        self.assertEqual(report["attempts"][-2]["reason"], "correctness_failed")

    def test_invalid_timings_and_nonrepeatable_gain_roll_back(self):
        generate = Mock(side_effect=[self.proposal, '{"block":512,"num_warps":2}'])
        evaluate = Mock(side_effect=[samples(float("nan"), 1), samples(80, 2),
                                     dict(samples(99, 3), accepted=True, improvement=5)])
        report = qwen_agent.run(generate, evaluate, "", self.out)
        self.assertEqual(report["attempts"][0]["reason"], "evaluation_failed")
        self.assertEqual(report["final"]["reason"], "below_threshold")
        self.assertEqual(report["winner"], "triton_1024")

    def test_unavailable_model_does_not_create_a_trial_result(self):
        evaluate = Mock()
        report = qwen_agent.run(Mock(side_effect=RuntimeError("offline")), evaluate, "", self.out)
        self.assertEqual(report["attempts"][0]["reason"], "generation_failed")
        self.assertIsNone(report["final"])
        evaluate.assert_not_called()
