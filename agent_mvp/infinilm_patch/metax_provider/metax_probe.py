"""Compile the pinned native MetaX GEMM provider, then check one raw AWQ projection."""
import ctypes
import hashlib
import json
import os
import shlex
import subprocess
import sys
import tempfile
import traceback
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _sources():
    manifest = json.loads((ROOT / "manifest.json").read_text(encoding="utf-8"))
    for name, expected in manifest["sha256"].items():
        if sha(ROOT / name) != expected:
            raise ValueError(f"Source checksum mismatch: {name}")
    return manifest


def _build(directory, report, abi):
    roots = (os.environ.get("MACA_PATH"), os.environ.get("MACA_HOME"), "/opt/maca", "/opt/maca-3.7.1")
    maca = next((Path(d) for d in roots if d and (Path(d) / "mxgpu_llvm/bin/mxcc").is_file()), None)
    if maca is None:
        raise FileNotFoundError("No MACA installation with mxgpu_llvm/bin/mxcc")
    mxcc = maca / "mxgpu_llvm/bin/mxcc"
    env = dict(os.environ, MACA_PATH=str(maca))
    # Consume compiler arguments once. No shell is involved.
    flags = shlex.split(env.pop("MCFLAGS", ""))
    rt = ROOT / "InfiniRT"
    ops = ROOT / "InfiniOps/src"
    generated = directory / "include"
    common = ["-O3", "-std=c++17", "-fPIC", "-fvisibility=hidden",
              f"-D_GLIBCXX_USE_CXX11_ABI={abi}", "-DWITH_METAX=1"]

    def launch(stage, args):
        report["stage"] = stage
        entry = dict(stage=stage, argv=[str(arg) for arg in args])
        report["compiler"].append(entry)
        print("BUILD", stage, flush=True)
        try:
            proc = subprocess.run(entry["argv"], cwd=directory, env=env, stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT, timeout=120, check=False)
        except subprocess.TimeoutExpired as exc:
            entry.update(timeout=True, log=(exc.output or b"").decode(errors="replace"))
            raise
        entry.update(returncode=proc.returncode, log=proc.stdout.decode(errors="replace"))
        if proc.returncode:
            print(entry["log"][:4000], flush=True)
            raise RuntimeError(f"{stage} failed with exit code {proc.returncode}")

    launch("generate_headers", [
        sys.executable, rt / "scripts/generate_public_headers.py", "--devices", "metax",
        "--runtime-header", rt / "src/runtime.h", "--output-dir", generated,
        "--source-output", directory / "runtime_dispatch.cc",
    ])
    # Compile in separate translation units. The two SDK projects both contain
    # device.h, data_type.h and dispatcher.h with different namespaces.
    launch("tensor_view", [mxcc, *common, "-I", rt / "src", "-c", rt / "src/tensor_view.cc",
                           "-o", "tensor_view.o"])
    launch("awq_and_gemm", [
        mxcc, *common, *flags, "-x", "maca", "-I", rt / "include", "-I", generated,
        "-I", ops, "-I", maca / "include", "-c", ROOT / "provider.maca", "-o", "provider.o",
    ])
    so = directory / "metax_provider.so"
    launch("link", [
        mxcc, "-shared", "-fPIC", "provider.o", "tensor_view.o", "-L", maca / "lib",
        "-L", maca / "lib64", "-lmcblas", "-lmcruntime", "-Wl,--no-undefined",
        f"-Wl,-rpath,{maca}/lib", f"-Wl,-rpath,{maca}/lib64", "-o", so,
    ])
    report.update(stage="load_provider", library_sha256=sha(so))
    lib = ctypes.CDLL(str(so))
    project = lib.project_awq_dynamic
    project.argtypes = (
        [ctypes.c_void_p] * 7
        + [ctypes.c_int] * 5
        + [ctypes.c_char_p, ctypes.c_size_t]
    )
    project.restype = ctypes.c_int
    return project


def _benchmark(path, project, report, torch, projection=None):
    import c500_awq as awq

    ref_file = ROOT / "reference.json"
    check = json.loads(ref_file.read_text(encoding="utf-8")) if ref_file.is_file() else None
    prefix, (w, z, s, _), ref = awq.load_projection(path, projection, return_name=True)
    if s.dtype != torch.bfloat16:
        raise ValueError(f"MetaX provider currently requires BF16 scales, got {s.dtype}")
    hashes = {"bf16": awq.sha(ref.bfloat16()), "fp32": awq.sha(ref)}
    independent = False
    reference_source = None
    if check and check.get("projection") == prefix and check.get("ct_exact"):
        if any(check[k]["sha256"] != v for k, v in hashes.items()):
            raise ValueError("Decoded projection differs from independent CT reference")
        independent, reference_source = True, "ct_reference.json"
    else:
        layout_path = ROOT / "generic_awq_layout_result.json"
        if layout_path.is_file():
            layout = json.loads(layout_path.read_text(encoding="utf-8"))
            matches = [p for p in layout.get("projections", []) if p.get("prefix") == prefix]
            if len(matches) == 1:
                entry = matches[0]
                if not entry.get("finite") or entry.get("sha256") != hashes["bf16"]:
                    raise ValueError("Decoded projection differs from verified CPU layout reference")
                independent, reference_source = True, "generic_awq_layout_result.json"
    group_size = int(ref.size(0) // s.size(0))
    report.update(stage="load_projection", projection=prefix, shape=list(ref.shape),
                  rows=awq.ROWS, group_size=group_size, rounds=awq.ROUNDS, repeats=awq.REPEATS,
                  warmup=awq.WARMUP, min_gain=awq.MIN_GAIN, max_relative_l2=awq.MAX_L2,
                  baseline="triton_1024", winner="triton_1024", attempts=[], final=None,
                  provider="project_awq_dynamic", independent_reference=independent,
                  reference_source=reference_source)
    report["decoded_sha256"] = hashes
    device = w.device.index
    k, n = map(int, ref.shape)
    groups = int(s.size(0))
    report["group_size"] = k // groups
    stream = torch.cuda.current_stream(device).cuda_stream
    report["non_default_stream"] = stream != torch.cuda.default_stream(device).cuda_stream
    error = ctypes.create_string_buffer(1024)
    weight_args = w.data_ptr(), z.data_ptr(), s.data_ptr()
    input_k = int(ref.size(0))

    def baseline(x):
        return x @ awq.fused(w, z, s, 1024)

    def candidate(x, expose_weights=False):
        expanded = s.new_empty((k, n))
        y = x.new_empty((x.size(0), n))
        status = project(x.data_ptr(), *weight_args, expanded.data_ptr(), y.data_ptr(), stream,
                         x.size(0), device, k, n, groups, error, len(error))
        if status:
            raise RuntimeError(error.value.decode(errors="replace"))
        return (y, expanded) if expose_weights else y

    def evaluate(seed):
        report["stage"] = f"correctness_seed_{seed}"
        trial = dict(name="metax_awq_infiniops", seed=seed, accepted=False, checks={}, peak_bytes={})
        gen = torch.Generator(device="cpu").manual_seed(seed)
        xs = {}
        for rows in awq.ROWS:
            x = torch.randn((rows, input_k), generator=gen).bfloat16()
            expected = x.float() @ ref
            gpu_x = xs[str(rows)] = x.cuda()
            actual, expanded = candidate(gpu_x, True)
            decoded_hash = awq.sha(expanded.cpu())
            if decoded_hash != hashes["bf16"]:
                raise ValueError(f"Native BF16 decoding mismatch: {decoded_hash}")
            y = actual.cpu()
            base = baseline(gpu_x).cpu()
            if not torch.isfinite(y).all() or not torch.isfinite(base).all():
                raise ValueError("Non-finite GEMM output")
            err = float((y.float() - expected).norm() / expected.norm())
            base_err = float((base.float() - expected).norm() / expected.norm())
            trial["checks"][str(rows)] = dict(
                native_weight_sha256=decoded_hash, output_sha256=awq.sha(y),
                baseline_output_sha256=awq.sha(base), exact=torch.equal(y, base),
                differing_elements=int((y != base).sum()), relative_l2=err,
                baseline_relative_l2=base_err, max_abs_vs_baseline=float((y.float() - base.float()).abs().max()))
            if not max(err, base_err) < awq.MAX_L2:
                raise ValueError(f"Relative L2 check failed for M={rows}: {err}, {base_err}")
            del expanded
            trial["peak_bytes"][str(rows)] = dict(
                baseline=awq.peak_bytes(baseline, gpu_x), candidate=awq.peak_bytes(candidate, gpu_x))
        report["stage"] = f"paired_timing_seed_{seed}"
        trial["exact"] = all(v["exact"] for v in trial["checks"].values())
        timing = awq.paired(baseline, candidate, xs)
        trial.update(timing, performance_reason=timing["reason"])
        if not trial["exact"]:
            trial.update(accepted=False, reason="output_mismatch")
        print("PROVIDER_TRIAL", seed, trial["reason"], trial["candidate_median_us"], flush=True)
        return trial

    seed = (check.get("seed") if independent and check.get("projection") == prefix
            and isinstance(check.get("seed"), int) else 42)
    report["seed"] = seed
    trial = evaluate(seed)
    report["attempts"].append(trial)
    if trial["accepted"]:
        final = report["final"] = evaluate(seed + 1)
        if final["accepted"]:
            report["winner"] = final["name"]
    report.update(stage="finished", ok=True, exact=trial["exact"] and
                  (report["final"] is None or report["final"]["exact"]))


def run(awq_file, out_json, projection=None):
    path, target = Path(awq_file), Path(out_json)
    if target.exists():
        raise FileExistsError(target)
    report = dict(started=datetime.now(timezone.utc).isoformat(), stage="source_checks", ok=False,
        scope="MetaX MACA raw AWQ decode + direct InfiniOps GEMM, one projection", compiler=[])
    try:
        sources = _sources()
        report.update(commits=sources["commits"], manifest_sha256=sha(ROOT / "manifest.json"),
                      sample_sha256=sha(path), stage="check_device")
        import torch
        report.update(device=torch.cuda.get_device_name(), torch=torch.__version__)
        if "metax" not in report["device"].lower():
            raise ValueError("A MetaX device is required")
        with tempfile.TemporaryDirectory(prefix="metax_", dir=target.parent) as temp:
            project = _build(Path(temp).resolve(), report, int(torch._C._GLIBCXX_USE_CXX11_ABI))
            with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
                _benchmark(path, project, report, torch, projection)
    except Exception:
        report.update(ok=False, error=traceback.format_exc())
        print(report["stage"], report["error"][-1800:], flush=True)
    report["finished"] = datetime.now(timezone.utc).isoformat()
    with target.open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2, allow_nan=False)
    print("PROVIDER_RESULT", report["ok"], report.get("winner"), target.name, sha(target), flush=True)
    return report


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit(
            "Usage: metax_probe.py AWQ_FILE OUT_JSON [PROJECTION_PREFIX]"
        )
    projection = sys.argv[3] if len(sys.argv) > 3 else None
    if not run(sys.argv[1], sys.argv[2], projection)["ok"]:
        raise SystemExit(1)
