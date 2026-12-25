import json
import unittest
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch
from safetensors.torch import save_file

from awq_layout import convert, decode_raw_awq, verify
from raw_awq import load_raw_awq_projection


class TestAWQ(unittest.TestCase):
    def test_cpu_decode_crosses_512_row_boundary(self):
        from qwen_w4 import cpu_linear
        n, k = 520, 256
        packed = torch.full((n, k // 8), 0x76543210, dtype=torch.int32)
        zeros = torch.full((n // 8, k // 128), 0x01234567, dtype=torch.int32)
        scales = (torch.arange(n * 2).reshape(n, 2) % 9 + 1).bfloat16()
        x = torch.eye(k, dtype=torch.bfloat16)[[0, 7, 128, 255]][None]
        expected = (torch.tensor([0, 7, 0, 7])[:, None] - (7 - torch.arange(n) % 8)) * scales[:, [0, 0, 1, 1]].T
        torch.testing.assert_close(cpu_linear(x, packed, zeros, scales)[0], expected, rtol=0, atol=0)

    def test_edge_q_projection_rejects_a_lost_boundary_row(self):
        import edge_w4_probe as probe
        if not probe.SAMPLE.is_file():
            self.skipTest("Local Qwen3.8 CT sample unavailable")
        torch.set_num_threads(2)
        with TemporaryDirectory() as directory:
            folder = Path(directory) / "probe"
            probe.make(folder, probe.SAMPLE)
            ref = bytearray((folder / probe.REFERENCE).read_bytes())
            out = torch.frombuffer(ref, dtype=torch.float32).reshape(-1, probe.N).bfloat16()
            control = folder / "rounded_cpu.bf16"
            control.write_bytes(probe.raw(out))
            self.assertTrue(probe.check(folder, control)["all_passed"])
            out[probe.ROWS[0] + 1].zero_()
            control.write_bytes(probe.raw(out))
            report = probe.check(folder, control)
            self.assertFalse(report["all_passed"])
            self.assertEqual(report["results"][1]["worst_row"], 1)
            control.write_bytes(probe.raw(out)[:-2])
            with self.assertRaisesRegex(ValueError, "file size"):
                probe.check(folder, control)
            with self.assertRaisesRegex(ValueError, "metadata"):
                probe.check(folder, control, probe.PREFIX[:-3] + "k")
            manifest = folder / "manifest.json"
            info = json.loads(manifest.read_bytes())
            info["seed"] += 1
            manifest.write_text(json.dumps(info))
            with self.assertRaisesRegex(ValueError, "seed"):
                probe.check(folder, control)
            fixture = folder / probe.INPUT
            data = bytearray(fixture.read_bytes())
            data[0] ^= 1
            fixture.write_bytes(data)
            info["sha256"][probe.INPUT] = sha256(data).hexdigest()
            manifest.write_text(json.dumps(info))
            with self.assertRaisesRegex(ValueError, "qweight"):
                probe.check(folder, control)

    def test_native_timing_must_be_complete_and_finite(self):
        from edge_w4_suite import samples
        raw = {str(m): [1.0] * 9 for m in (1, 16, 128)}
        self.assertEqual(samples(raw)["16"], 1.0)
        for invalid in [None, [1] * 8] + [[x] * 9 for x in (0, -1, True, float("nan"), float("inf"))]:
            with self.assertRaises(ValueError):
                samples({**raw, "16": invalid})

    def test_resume_does_not_accept_changed_raw_timings_with_unchanged_median(self):
        import edge_w4_suite as suite
        if not suite.probe.SAMPLE.is_file():
            self.skipTest("Local Qwen3.8 CT sample unavailable")

        def rounded_control(exe, folder, output, info):
            data = bytearray((folder / suite.probe.REFERENCE).read_bytes())
            out = torch.frombuffer(data, dtype=torch.float32).bfloat16()
            (folder / output).write_bytes(suite.probe.raw(out))
            return {str(m): [1.0] * 9 for m in suite.probe.ROWS}

        with TemporaryDirectory() as tmp, patch.object(suite, "LABELS", suite.LABELS[:1]), \
                patch.object(suite, "environment", return_value=("cpu control", {})), \
                patch.object(suite, "invoke", side_effect=rounded_control) as execute:
            args = Path(__file__), Path(tmp), 46
            suite.run(*args)
            suite.run(*args)
            self.assertEqual(execute.call_count, 2)
            record = Path(tmp) / suite.LABELS[0] / "result.json"
            result = json.loads(record.read_bytes())
            result["timings"][0]["samples_us"]["1"][2] = 7.0
            record.write_text(json.dumps(result))
            with self.assertRaisesRegex(ValueError, "summary"):
                suite.run(*args)

    def test_raw_decoder_roundtrip_for_arbitrary_projection(self):
        torch.manual_seed(7)
        k, n, groups = 256, 64, 2
        values = torch.randint(0, 16, (k, n), dtype=torch.int32)
        zero = torch.randint(0, 16, (groups, n), dtype=torch.int32)
        scales = torch.rand((groups, n), dtype=torch.float32).bfloat16() + 0.25
        qweight = sum(values[:, i::8] << shift for i, shift in
                      enumerate((0, 16, 4, 20, 8, 24, 12, 28)))
        qzeros = sum(zero[:, i::8] << shift for i, shift in
                     enumerate((0, 16, 4, 20, 8, 24, 12, 28)))
        expected = ((values.reshape(groups, k // groups, n) - zero[:, None]).float()
                    * scales.float()[:, None]).reshape(k, n)
        actual = decode_raw_awq(qweight, qzeros, scales)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_raw_projection_loader_selects_dynamic_shape(self):
        torch.manual_seed(19)
        k, n, groups = 256, 64, 2
        values = torch.randint(0, 16, (k, n), dtype=torch.int32)
        zero = torch.randint(0, 16, (groups, n), dtype=torch.int32)
        scales = torch.rand((groups, n), dtype=torch.float32).bfloat16() + 0.25
        shifts = (0, 16, 4, 20, 8, 24, 12, 28)
        qweight = sum(values[:, i::8] << shift for i, shift in enumerate(shifts))
        qzeros = sum(zero[:, i::8] << shift for i, shift in enumerate(shifts))
        expected = ((values.reshape(groups, k // groups, n) - zero[:, None]).float()
                    * scales.float()[:, None]).reshape(k, n)
        tensors = {}
        for prefix in ("model.layers.0.proj_q", "model.layers.0.proj_k"):
            tensors[prefix + ".qweight"] = qweight.clone()
            tensors[prefix + ".qzeros"] = qzeros.clone()
            tensors[prefix + ".scales"] = scales.clone()
        with TemporaryDirectory() as directory:
            path = Path(directory) / "awq.safetensors"
            save_file(tensors, str(path))
            with self.assertRaisesRegex(ValueError, "Specify one projection"):
                load_raw_awq_projection(path)
            name, (weight, zeros, actual_scales), actual = load_raw_awq_projection(path, "proj_k")
        self.assertEqual(name, "model.layers.0.proj_k")
        self.assertEqual((tuple(weight.shape), tuple(zeros.shape), tuple(actual_scales.shape)),
                         ((k, n // 8), (groups, n // 8), (groups, n)))
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_fused_qkv_layout_and_corruption(self):
        torch.set_num_threads(1)
        n = 10240
        data = {
            "weight_shape": torch.tensor([n, 128]),
            "weight_packed": ((torch.arange(n) % 16) * 0x11111111).int()[:, None].expand(n, 16),
            "weight_zero_point": torch.full((n // 8, 1), 0x76543210, dtype=torch.int32),
            "weight_scale": torch.arange(1, n + 1).bfloat16()[:, None],
        }
        awq = convert(data, "layer.in_proj_qkv")
        self.assertEqual(awq["layer.in_proj_q.qweight"][0, 0].item(), 0x75316420)
        self.assertEqual(awq["layer.in_proj_k.qzeros"][0, 0].item(), 0x75316420)
        self.assertEqual(awq["layer.in_proj_v.scales"].shape, (1, 6144))
        self.assertEqual(awq["layer.in_proj_v.scales"][0, 0], data["weight_scale"][4096, 0])
        verify(data, "layer.in_proj_qkv", awq)
        for field, error in (("qzeros", "Zero point"), ("qweight", "Weight")):
            tensor = awq["layer.in_proj_v." + field]
            tensor[-1, -1] ^= 1
            with self.assertRaisesRegex(ValueError, error):
                verify(data, "layer.in_proj_qkv", awq)
            tensor[-1, -1] ^= 1
