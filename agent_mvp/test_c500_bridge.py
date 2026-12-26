import unittest
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import torch
from safetensors.torch import save_file

import c500_bridge as bridge


class TestBridge(unittest.TestCase):
    def test_rejects_implicit_device_execution(self):
        cli = Path(bridge.__file__)
        for flags, message in [(['--run'], '--run requires --projection'),
                               (['--projection', 'all'], '--projection requires --run'),
                               (['--run', '--projection', 'all'], '--run requires --smoke and --bridge')]:
            p = subprocess.run([sys.executable, '-B', str(cli), 'missing', 'missing', *flags],
                               text=True, capture_output=True)
            self.assertEqual(p.returncode, 2)
            self.assertIn(message, p.stderr)

    def test_equality_uses_bf16_bytes_not_fp32_rounding(self):
        ref = torch.tensor([[1.0, 0.0]])
        actual = torch.tensor([[1.0078125, 0.0]], dtype=torch.bfloat16)
        check = bridge.check_outputs(actual, actual.clone(), ref)
        self.assertTrue(check['passed'])
        self.assertEqual(check['relative_l2'], 0.0078125)
        baseline = actual.clone()
        baseline[0, 1] = -0.0
        check = bridge.check_outputs(actual, baseline, ref)
        self.assertFalse(check['passed'])
        self.assertEqual((check['differing_elements'], check['differing_bytes']), (1, 1))

    def test_one_bad_row_fails_even_when_both_paths_match(self):
        ref = torch.tensor([[1000.], [1.]])
        actual = torch.tensor([[1000.], [0.]], dtype=torch.bfloat16)
        check = bridge.check_outputs(actual, actual, ref)
        self.assertTrue(check['exact_bf16'])
        self.assertLess(check['relative_l2'], .01)
        self.assertFalse(check['passed'])

    def test_qkv_preserves_label_and_channel_order(self):
        prefix = 'model.language_model.layers.1.linear_attn.in_proj_'
        data = {}
        for i, part in enumerate('qkv', 1):
            key = prefix + part
            data[key + '.qweight'] = torch.full((128, 8), i * 0x11111111, dtype=torch.int32)
            data[key + '.qzeros'] = torch.zeros((1, 8), dtype=torch.int32)
            data[key + '.scales'] = torch.ones((1, 64), dtype=torch.bfloat16)
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / 'sample.safetensors'
            index = dict.fromkeys(data, path.name)
            save_file(data, str(path))
            name, _, ref = bridge._projection(path.parent, index, 'linear_attn.in_proj_qkv')
            self.assertEqual(name, prefix + 'qkv')
            self.assertEqual(ref.shape, (128, 192))
            self.assertEqual(ref[0, ::64].tolist(), [1, 2, 3])

    def test_wrong_group_size_cannot_reach_bridge(self):
        key = 'model.language_model.layers.1.mlp.gate_proj.'
        data = {key + 'qweight': torch.zeros((128, 8), dtype=torch.int32),
                key + 'qzeros': torch.zeros((2, 8), dtype=torch.int32),
                key + 'scales': torch.ones((2, 64), dtype=torch.bfloat16)}
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / 'sample.safetensors'
            save_file(data, str(path))
            with self.assertRaisesRegex(ValueError, 'G128'):
                bridge._projection(path.parent, dict.fromkeys(data, path.name), 'mlp.gate_proj')
