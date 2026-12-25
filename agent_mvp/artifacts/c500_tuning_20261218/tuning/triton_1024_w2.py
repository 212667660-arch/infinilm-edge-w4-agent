"""Single-process AWQ G128 benchmark. Run beside w4_search.py and agent_loop.py."""
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from statistics import median

import torch
import triton
import triton.language as tl
from safetensors.torch import load_file

from w4_search import MAX_L2, MIN_GAIN, _judge, _time_us

ROOT = Path(__file__).resolve().parent
ROWS = (1, 16, 128)
ROUNDS, REPEATS, WARMUP = 9, 20, 10


@triton.jit
def _unpack(W, Z, S, Out, N: tl.constexpr, B: tl.constexpr):
    # Raw InfiniLM AWQ GEMM, contiguous K x N. N is divisible by 8.
    i = tl.program_id(0) * B + tl.arange(0, B)
    col = i % N
    group = (i // (128 * N)) * N + col
    shift = ((col % 2) * 4 + (col % 8) // 2) * 4
    q = (tl.load(W + i // 8) >> shift) & 15
    z = (tl.load(Z + group // 8) >> shift) & 15
    scale = tl.load(S + group).to(tl.float32)
    tl.store(Out + i, (q - z).to(tl.float32) * scale)


def fused(w, z, s, block):
    k, n = w.size(0), s.size(1)
    if k * n % block:
        raise ValueError("block must divide the full AWQ projection")
    out = s.new_empty((k, n))
    _unpack[(k * n // block,)](w, z, s, out, n, block, num_warps=2)
    return out


def torch_decode(w, z, s, shifts, dtype):
    def decode(t):
        return ((t[..., None] >> shifts) & 15).flatten(1).to(dtype)

    q = decode(w).reshape(s.size(0), 128, -1)
    return ((q - decode(z)[:, None]) * s[:, None]).flatten(0, 1)


def sha(t):
    return hashlib.sha256(t.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def load_projection(path):
    data = load_file(str(path))
    prefix = "model.language_model.layers.3.self_attn.k_proj."
    w, z, s = (data[prefix + name] for name in ("qweight", "qzeros", "scales"))
    if (w.shape != (5120, 128) or z.shape != (40, 128) or s.shape != (40, 1024)
            or w.dtype != torch.int32 or z.dtype != torch.int32 or s.dtype != torch.bfloat16
            or not all(t.is_contiguous() for t in (w, z, s))
            or not torch.isfinite(s).all() or (s <= 0).any()):
        raise ValueError("Unexpected K projection layout")
    shifts = torch.tensor([0, 16, 4, 20, 8, 24, 12, 28], dtype=torch.int32)
    ref = torch_decode(w, z, s, shifts, torch.float32)
    return (w.cuda(), z.cuda(), s.cuda(), shifts.cuda()), ref


def samples(fn, *args):
    _time_us(fn, args, WARMUP)
    return [_time_us(fn, args, REPEATS) for _ in range(ROUNDS)]


def peak_bytes(fn, x):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = torch.cuda.memory_allocated()
    fn(x)
    torch.cuda.synchronize()
    return torch.cuda.max_memory_allocated() - start


def paired(first, second, inputs):
    a, b = {}, {}
    for m, x in inputs.items():
        a[m], b[m] = [], []
        order = ((first, a[m]), (second, b[m]))
        for fn, _ in order:
            _time_us(fn, (x,), WARMUP)
        for i in range(ROUNDS):
            for fn, times in (order if i % 2 == 0 else order[::-1]):
                times.append(_time_us(fn, (x,), REPEATS))
    result = dict(baseline_us=a, candidate_us=b)
    result["reason"] = _judge(result)
    result["accepted"] = result["reason"] == "accepted"
    return result


@torch.inference_mode()
def run(path, target, reference_file=None):
    path, target = Path(path), Path(target)
    if target.exists():
        raise FileExistsError(target)
    ref_file = Path(reference_file) if reference_file else path.with_name("reference.json")
    check = json.loads(ref_file.read_text(encoding="utf-8"))
    (w, z, s, shifts), ref = load_projection(path)
    hashes = {"bf16": sha(ref.bfloat16()), "fp32": sha(ref)}
    if not check["ct_exact"] or any(check[k]["sha256"] != v for k, v in hashes.items()):
        raise ValueError("Decoded projection differs from independent CT reference")
    report = dict(
        started=datetime.now(timezone.utc).isoformat(), device=torch.cuda.get_device_name(),
        torch=torch.__version__, triton=triton.__version__, projection=check["projection"],
        shape=list(ref.shape), group_size=128, rows=ROWS, rounds=ROUNDS, repeats=REPEATS,
        warmup=WARMUP, min_gain=MIN_GAIN, max_relative_l2=MAX_L2, decoded_sha256=hashes,
        sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in
                (path, ref_file, Path(__file__), ROOT / "w4_search.py", ROOT / "agent_loop.py")},
        baseline="torch_fp32", attempts=[], final=None, winner="torch_fp32")

    def baseline():
        return torch_decode(w, z, s, shifts, torch.float32).bfloat16()

    def linear(x):
        return x @ baseline()

    expanded = baseline()
    torch.testing.assert_close(expanded.cpu(), ref.bfloat16(), rtol=0, atol=0)

    def prepare(seed):
        gen = torch.Generator().manual_seed(seed)
        xs, errors, norms = {}, {}, {}
        for m in ROWS:
            x = torch.randn((m, ref.size(0)), generator=gen).bfloat16()
            expected = x.float() @ ref
            gpu_x = xs[str(m)] = x.cuda()
            actual = linear(gpu_x).cpu().float()
            norms[str(m)] = float(expected.norm())
            err = errors[str(m)] = float((actual - expected).norm() / expected.norm())
            if not err < MAX_L2:
                raise ValueError(f"Baseline relative L2 {err} for {m} rows")
        return xs, dict(seed=seed, relative_l2=errors, fp32_output_l2=norms)

    inputs, report["correctness"] = prepare(check["seed"])
    profile = report["profile"] = dict(
        unpack_us=samples(lambda _: baseline(), w),
        matmul_us={m: samples(torch.matmul, x, expanded) for m, x in inputs.items()},
        peak_bytes={m: peak_bytes(linear, x) for m, x in inputs.items()})
    candidates = {"torch_bf16": lambda: torch_decode(w, z, s, shifts, torch.bfloat16)}
    if median(profile["unpack_us"]) > min(map(median, profile["matmul_us"].values())):
        for block in (512, 1024, 2048):
            candidates[f"triton_{block}"] = lambda b=block: fused(w, z, s, b)

    def evaluate(name, xs):
        decode = candidates[name]
        trial = dict(name=name, accepted=False, stage="compile_and_check")
        try:
            actual = decode()
            torch.testing.assert_close(actual.cpu(), ref.bfloat16(), rtol=0, atol=0)
            trial["decoded_sha256"] = sha(actual.cpu())

            def candidate(x):
                return x @ decode()

            for x in xs.values():
                torch.testing.assert_close(candidate(x), linear(x), rtol=0, atol=0)
            trial.update(exact=True, stage="performance")
            trial["unpack_us"] = samples(lambda _: decode(), w)
            trial["peak_bytes"] = {m: peak_bytes(candidate, x) for m, x in xs.items()}
            trial.update(paired(linear, candidate, xs))
        except Exception as error:
            trial.update(reason=trial["stage"] + "_failed", error=str(error)[:2000])
        print(name, trial["reason"], trial.get("candidate_median_us", trial.get("error")), flush=True)
        return trial

    for name in candidates:
        report["attempts"].append(evaluate(name, inputs))
    eligible = [t for t in report["attempts"] if t["accepted"]]
    if eligible:
        best = max(eligible, key=lambda t: t["improvement"])
        fresh, report["recheck"] = prepare(check["seed"] + 1)
        final = report["final"] = evaluate(best["name"], fresh)
        if final["accepted"]:
            report["winner"] = best["name"]
    report["finished"] = datetime.now(timezone.utc).isoformat()
    with target.open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2, allow_nan=False)
    print("AWQ_RESULT", report["winner"], target.name, hashlib.sha256(target.read_bytes()).hexdigest())
    return report


if __name__ == "__main__":
    import sys
    run(*sys.argv[1:])
