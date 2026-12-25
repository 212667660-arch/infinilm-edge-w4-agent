"""Run the real InfiniLM W4 projection suite, resuming only verified results."""
import argparse
import json
import math
from pathlib import Path
from statistics import median
import subprocess
import tempfile

import torch

import edge_w4_probe as probe
from fetch_qwen38 import digest
from mixed_awq import LAYERS, write_json

LABELS = ("1.linear_attn.in_proj_q", "1.linear_attn.in_proj_k", "1.linear_attn.in_proj_v",
          "1.linear_attn.in_proj_z", "1.linear_attn.out_proj", "3.self_attn.o_proj",
          "1.mlp.down_proj", "1.mlp.gate_proj", "1.mlp.up_proj")


def samples(raw, rows=probe.ROWS):
    if not isinstance(raw, dict) or set(raw) != {str(m) for m in rows}:
        raise ValueError("Incomplete benchmark rows")
    for row in raw.values():
        if not isinstance(row, list) or len(row) != 9 or any(
                type(x) not in (float, int) or not math.isfinite(x) or x <= 0 for x in row):
            raise ValueError("Invalid benchmark timing")
    return {key: median(row) for key, row in raw.items()}


def invoke(exe, folder, output, info):
    command = [str(exe), probe.INPUT, output, str(info["k"]), str(info["n"])]
    proc = subprocess.run(command, cwd=folder, capture_output=True, text=True, timeout=90)
    if proc.returncode:
        raise RuntimeError(f"Native projection failed ({proc.returncode}): {proc.stderr[-500:]}")
    return json.loads(proc.stdout.strip().splitlines()[-1])


def environment(exe):
    try:
        device = subprocess.check_output(["nvidia-smi", "-i", "0", "--query-gpu=name,driver_version",
                                          "--format=csv,noheader"], text=True, timeout=10).strip()
    except (FileNotFoundError, subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
        # NVML may be unavailable even when the Windows CUDA driver is usable.
        import ctypes as ct
        if not hasattr(ct, "WinDLL"):
            raise
        cuda = ct.WinDLL("nvcuda.dll", winmode=0x800)  # System32 only
        count, version, name = ct.c_int(), ct.c_int(), ct.create_string_buffer(128)
        if (cuda.cuInit(0) or cuda.cuDeviceGetCount(ct.byref(count)) or count.value != 1 or
                cuda.cuDeviceGetName(name, len(name), 0) or cuda.cuDriverGetVersion(ct.byref(version))):
            raise RuntimeError("Cannot identify a single CUDA device") from exc
        device = f"{name.value.decode('ascii')}, CUDA driver API {version.value} (NVML unavailable)"
    build = {p.name: digest(p) for p in [exe, *sorted(exe.parent.glob("*.dll"))]}
    return device, build


def run(exe, root, seed):
    exe = exe.resolve(strict=True)
    root.mkdir(exist_ok=True, parents=True)
    device, build = environment(exe)
    results = []
    summary = root / "summary.json"
    old = json.loads(summary.read_bytes()) if summary.exists() else None
    if old is not None and len(old["projections"]) != len(LABELS):
        raise ValueError("Incomplete saved summary")
    for label in LABELS:
        dest = root / label
        name = LAYERS + label
        if not dest.exists():
            if old is not None:
                raise ValueError(f"Missing completed projection: {label}")
            source = probe.SAMPLE if label in LABELS[:3] else probe.SAMPLE.parent / (label + ".safetensors")
            with tempfile.TemporaryDirectory(dir=root) as tmp:
                folder = Path(tmp) / "data"
                info = probe.make(folder, source, name, seed)
                timings = []
                for output in ("native.bf16", "repeat.bf16"):
                    raw = invoke(exe, folder, output, info)
                    timings.append(dict(samples_us=raw, median_us=samples(raw)))
                    check = probe.check(folder, folder / output, name)
                    if not check["all_passed"]:
                        write_json(root / (label + ".failed.json"), check)
                        raise ValueError(f"FP32 reference mismatch: {label}")
                if digest(folder / "native.bf16") != digest(folder / "repeat.bf16"):
                    raise ValueError(f"Repeat output differs: {label}")
                write_json(folder / "result.json", dict(device=device, build=build, timings=timings,
                                                         seed=seed, check=check))
                folder.rename(dest)
        record = json.loads((dest / "result.json").read_bytes())
        info = json.loads((dest / "manifest.json").read_bytes())
        check = probe.check(dest, dest / "native.bf16", name)
        if (record["build"] != build or record["device"] != device or record["seed"] != seed
                or info["seed"] != seed or not check["all_passed"] or record["check"] != check
                or digest(dest / "repeat.bf16") != check["result_sha256"] or len(record["timings"]) != 2
                or any(samples(t["samples_us"]) != t["median_us"] for t in record["timings"])):
            raise ValueError(f"Result changed or incompatible with current run: {label}")
        worst = max(x["worst_row_relative_l2"] for x in check["results"])
        row = dict(label=label, k=info["k"], n=info["n"], worst_row_l2=worst,
                   result_sha256=check["result_sha256"], timings=[t["median_us"] for t in record["timings"]])
        if old is None or "record_sha256" in old["projections"][len(results)]:
            row["record_sha256"] = digest(dest / "result.json")
        results.append(row)
        print(f"{label} {info['k']}x{info['n']} max row L2 {worst:.4%}, identical repeat", flush=True)
    report = dict(device=device, build=build, model_revision=probe.MS_REV, seed=seed, native_w4=True,
                  full_model=False, contest_edge_verified=False, rows=list(probe.ROWS), warmup=10, repeats=20,
                  rounds=9, scope="synchronized wall time per forward, excluding setup and copies",
                  projections=results, shape_count=len({(r['k'], r['n']) for r in results}))
    if old is None:
        write_json(summary, report)
    elif old != report:
        raise ValueError("Saved summary does not match verified projections")
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("exe", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--seed", type=int, default=46)
    args = p.parse_args()
    torch.set_num_threads(2)
    run(args.exe, args.output, args.seed)
