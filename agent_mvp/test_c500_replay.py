"""Negative controls for the recorded C500 run. No model or GPU needed."""
import unittest

import c500_replay as replay


class LongReplay(unittest.TestCase):
    def setUp(self):
        folder = replay.ROOT / 'r31_long01'
        self.trials = replay.read(folder / 'trials.jsonl')
        self.saved = replay.read(folder / 'result.json')

    def timings(self):
        return replay.long_timings(self.trials, self.saved['tokens'])

    def test_changed_token_with_same_answer(self):
        self.trials[3]['rows']['copy']['output_token_ids'][3] += 1
        with self.assertRaisesRegex(ValueError, 'copy generation'):
            self.timings()

    def test_incomplete_pair(self):
        self.trials.pop()
        with self.assertRaisesRegex(ValueError, 'reordered trial'):
            self.timings()

    def test_regression_cannot_be_accepted(self):
        for t in self.trials:
            if t['side'] == 'candidate':
                t['rows']['reverse']['us'] *= 2
        result = self.timings()
        self.assertEqual(result['reason'], 'row_regression')
        with self.assertRaisesRegex(ValueError, 'final verdict'):
            replay.verdict(result, result.copy())

    def test_changed_summary_time(self):
        self.saved['candidate_us']['copy'][2] += 1
        with self.assertRaisesRegex(ValueError, 'final verdict'):
            replay.verdict(dict(self.saved, **self.timings()), self.saved)
