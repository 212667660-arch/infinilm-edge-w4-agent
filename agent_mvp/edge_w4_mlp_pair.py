"""Compare separate and packed gate/up W4 calls on the real first-layer MLP."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import time

import torch

import edge_w4_mlp as mlp
import edge_w4_probe as probe
from edge_w4_suite import samples
from fetch_qwen38 import digest
from w4_search import _judge

ROWS = (1, 16, 128)
HIDDEN = 5120


def split_outputs(data):
    if len(data) != 2 * 2 * sum(ROWS) * HIDDEN:
        raise ValueError("Unexpected paired output size")
    separate, packed, offset = bytearray(), bytearray(), 0
    for rows in ROWS:
        size = rows * HIDDEN * 2
        separate.extend(data[offset:offset + size])
        offset += size
        packed.extend(data[offset:offset + size])
        offset += size
    return bytes(separate), bytes(packed)


def run(exe, evidence_root, output_root):
    exe = Path(exe).resolve(strict=True)
    evidence_root = Path(evidence_root).resolve(strict=True)
    output_root = Path(output_root).resolve()
    run_dir = output_root / str(time.time_ns())
    run_dir.mkdir(parents=True)
    results = []

    for seed in (46, 97):
        folder = evidence_root / str(seed)
        manifest = json.loads((folder / "manifest.json").read_bytes())
        fixture = folder / "fixture.bin"
        reference = (folder / "reference.f32").read_bytes()
        if (manifest["seed"] != seed or digest(fixture) != manifest["fixture_sha256"]
                or sha256(reference).hexdigest() != manifest["reference_sha256"]):
            raise ValueError(f"Changed source fixture or reference: seed {seed}")

        outputs, timings = [], []
        for repeat in (1, 2):
            output = run_dir / f"seed{seed}_run{repeat}.bin"
            process = subprocess.run([str(exe), str(fixture), str(output)], cwd=exe.parent,
                                     capture_output=True, text=True, timeout=180)
            if process.returncode:
                raise RuntimeError(f"Native pair failed for seed {seed}: {process.stderr[-1000:]}")
            raw = output.read_bytes()
            outputs.append(split_outputs(raw))
            timings.append(json.loads(process.stdout.strip().splitlines()[-1]))

        separate, packed = outputs[0]
        repeat_separate, repeat_packed = outputs[1]
        if separate != repeat_separate or packed != repeat_packed:
            raise ValueError(f"Independent process outputs differ: seed {seed}")
        separate_check = probe.score(separate, reference, HIDDEN, "mlp.separate_gate_up")
        packed_check = probe.score(packed, reference, HIDDEN, "mlp.packed_gate_up")
        if not separate_check["all_passed"] or not packed_check["all_passed"]:
            raise ValueError(f"MLP candidate failed FP32 reference: seed {seed}")
        separate_values = torch.frombuffer(bytearray(separate), dtype=torch.bfloat16).float()
        packed_values = torch.frombuffer(bytearray(packed), dtype=torch.bfloat16).float()
        difference = packed_values - separate_values

        timing = timings[0]
        for values in timings:
            samples(values["separate_us"])
            samples(values["packed_us"])
        judged = {"baseline_us": timing["separate_us"],
                  "candidate_us": timing["packed_us"]}
        judged["reason"] = _judge(judged) if separate == packed else "correctness_failed"
        judged["accepted"] = judged["reason"] == "accepted"
        trial = dict(
            seed=seed,
            baseline="separate_gate_up",
            candidate="packed_gate_up",
            exact_between_paths=separate == packed,
            different_bf16_values=int(torch.count_nonzero(difference)),
            relative_l2_vs_separate=float(difference.norm() /
                                           separate_values.norm().clamp_min(1e-12)),
            max_abs_difference=float(difference.abs().max()),
            deterministic_across_processes=True,
            separate_check=separate_check,
            packed_check=packed_check,
            separate_sha256=sha256(separate).hexdigest(),
            packed_sha256=sha256(packed).hexdigest(),
            timing_samples_us=timing,
            decision=judged,
        )
        results.append(trial)

    accepted = all(r["decision"]["reason"] == "accepted" for r in results)
    report = dict(
        model_revision=mlp.probe.MS_REV,
        hardware="NVIDIA RTX 4060 Laptop, W4Execution with NVIDIA Marlin",
        rows=ROWS,
        relative_l2_limit=probe.LIMIT,
        min_improvement=0.03,
        baseline="separate_gate_up",
        candidate="packed_gate_up",
        winner="packed_gate_up" if accepted else "separate_gate_up",
        accepted=accepted,
        full_model=False,
        contest_edge_verified=False,
        trials=results,
        output_dir=str(run_dir),
    )
    (run_dir / "summary.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("exe", type=Path)
    parser.add_argument("evidence_root", type=Path)
    parser.add_argument("output_root", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    print(json.dumps(run(args.exe, args.evidence_root, args.output_root),
                     ensure_ascii=False, indent=2, allow_nan=False))
