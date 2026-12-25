import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

import w4_search


class W4SearchTest(unittest.TestCase):
    def setUp(self):
        workspace = tempfile.TemporaryDirectory()
        self.addCleanup(workspace.cleanup)
        self.args = (torch.tensor([[0xF0, 0x2A], [0xE1, 0xB4]], dtype=torch.uint8),
                     torch.tensor([[0.5, 2], [1, 0.25]], dtype=torch.bfloat16),
                     torch.tensor([[3, 8], [15, 0]], dtype=torch.int8))
        self.options = dict(source="hand decoded", artifact_dir=workspace.name, rows=(3,),
                            rounds=3, repeats=1,
                            reference_weight=torch.tensor([[-1.5, 6, 4, -12], [-14, -1, 1, 2.75]]))

    def test_rejects_fixed_zero_before_benchmark(self):
        edits = w4_search.EDITS + (("wrong", "zero[..., None]", "8"),)
        with patch.object(w4_search, "EDITS", edits):
            report = w4_search.search(*self.args, **self.options)
        records = json.loads(Path(report["result_path"]).read_text())["attempts"]
        for valid in records[:-1]:
            self.assertEqual(len(valid["candidate_us"]["3"]), 3)
            self.assertTrue(all(us > 0 for us in valid["candidate_us"]["3"]))
        self.assertFalse(records[-1]["accepted"])
        self.assertEqual(records[-1]["reason"], "correctness_failed")
        self.assertNotIn("candidate_us", records[-1])

    def test_rolls_back_when_gain_does_not_repeat(self):
        # Two warmups, then three pairs ordered AB, BA, AB for each comparison.
        timings = [1, 1, 10, 5, 5, 10, 10, 5, 1, 1, 10, 11, 11, 10, 10, 11]
        with patch.object(w4_search, "EDITS", w4_search.EDITS[:1]), \
                patch.object(w4_search, "_time_us", side_effect=timings):
            report = w4_search.search(*self.args, **self.options)
        self.assertTrue(report["attempts"][0]["accepted"])
        self.assertFalse(report["final"]["accepted"])
        self.assertEqual(report["winner"], "baseline")

    def test_invalid_baseline_aborts_instead_of_selecting_it(self):
        with patch.object(w4_search, "MAX_L2", 0):
            with self.assertRaisesRegex(ValueError, "baseline.*relative L2"):
                w4_search.search(*self.args, **self.options)

    def test_sibling_blocks_include_the_last_partial_output(self):
        self.assertEqual(list(w4_search._block_sizes(1024, 5120)), [64, 128])
        args = [t.repeat(3, 1)[:5] for t in self.args]
        opts = dict(self.options, reference_weight=self.options["reference_weight"].repeat(3, 1)[:5])

        def elapsed(fn, args, repeats):
            if fn is torch.matmul:
                return 1
            return {"baseline": 10, "block_2": 8, "block_4": 7}[Path(fn.__code__.co_filename).stem]

        with patch.object(w4_search, "EDITS", ()), \
                patch.object(w4_search, "_block_sizes", return_value=[2, 4]), \
                patch.object(w4_search, "_time_us", side_effect=elapsed):
            report = w4_search.search(*args, **opts)
        self.assertTrue(all(a["accepted"] for a in report["attempts"]))
        self.assertEqual([a["parent"] for a in report["attempts"]], ["baseline", "baseline"])
        self.assertEqual(report["winner"], "block_4")
