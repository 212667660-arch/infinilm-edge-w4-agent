"""Layer 1 only: InfiniLM W4 projection frames, CPU state updates and residuals."""
import argparse
import json
import struct
import subprocess
import zipfile
from contextlib import contextmanager
from threading import Timer
from typing import NamedTuple
from time import perf_counter_ns
from hashlib import sha256
from pathlib import Path

import torch
import torch.nn.functional as F
import transformers
from safetensors.torch import load_file
from transformers.models.qwen3_next.modeling_qwen3_next import (
    torch_chunk_gated_delta_rule, torch_recurrent_gated_delta_rule,
)

import edge_w4_probe as probe
from edge_w4_suite import environment, samples
from mixed_awq import LAYERS, write_json
from w4_search import MIN_GAIN, _judge

ART = Path(__file__).resolve().parent / "artifacts"
SUITE = ART / "edge_w4_suite_20261224"
PREFIXES = (8, 1, 4, 7)
NORM_SHA = "71f74ff5367ba2ca19f97bca68a563e2c8705e88fbbfbfd6689605af1fc69936"
INPUT_SHA = "e16e48ce1a8d904c689de98f61f6163b720b9536e96407c0bc97504838ce2a4d"
REFERENCE_SHA = "acbb53d2daec4f5b4539753259c6b932dc136c5f155dcf9f78fff54e1a2d7260"


def reference_file(name, original, public):
    """Historical records name the original archive. Public copies omit logs and scripts."""
    path = ART / name
    return (path, original) if path.exists() else (path.with_suffix('.public.zip'), public)


REFERENCE_ZIP, REFERENCE_FILE_SHA = reference_file(
    "c500_layer1_r81_cpu_evidence_20261225.zip", REFERENCE_SHA,
    "e705eec640979629b66bd86ef78ca8fe7485ce56db33cee93e1af8fa9961cbc4")


def bf16(data, width):
    return torch.frombuffer(bytearray(data), dtype=torch.bfloat16).reshape(-1, width)


def parameters():
    path = ART / "edge_w4_linear_attn_reference_20261224/linear_bf16.safetensors"
    if sha256(path.read_bytes()).hexdigest() != "187e7e9419713af129a87c14e36f05b884cd8a3ed4a59bb53328aa151bd13918":
        raise ValueError("Wrong linear attention weights")
    prefix = LAYERS + "1.linear_attn."
    w = {k[len(prefix):]: v for k, v in load_file(str(path)).items()}
    w["norm.weight"] = load_file(str(probe.SAMPLE))[prefix + "norm.weight"]
    if sha256(probe.raw(w["norm.weight"])).hexdigest() != "fd2ee76b9b9d37a5649582b580f65b1bca01705390a2d8d6b7140971a441bfb7":
        raise ValueError("Wrong gated norm")
    norms = ART / "c500_layer1_norms_r8_20261225.zip"
    if sha256(norms.read_bytes()).hexdigest() != NORM_SHA:
        raise ValueError("Wrong decoder norms")
    with zipfile.ZipFile(norms) as z:
        for key in ("input_layernorm", "post_attention_layernorm"):
            w[key] = bf16(z.read(key + ".bf16"), 5120).reshape(5120)
    return w


PROJECTIONS = ('linear_attn.in_proj_q', 'linear_attn.in_proj_k', 'linear_attn.in_proj_v',
               'linear_attn.in_proj_z', 'linear_attn.out_proj', 'mlp.gate_proj', 'mlp.up_proj', 'mlp.down_proj')


class Resident(NamedTuple):
    process: subprocess.Popen
    slots: dict


@contextmanager
def resident(exe):
    """One local W4 process for this layer. Only send a frame after reading the previous result."""
    paths, slots = [], {}
    for index, label in enumerate(PROJECTIONS):
        path = SUITE / ('1.' + label)
        meta, _, _ = probe.checked_fixture(path, LAYERS + path.name)
        paths.append(str(path / probe.INPUT))
        slots[label] = (index, meta['k'], meta['n'])
    with subprocess.Popen([str(exe), '--layer', *paths], stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
        watchdog = Timer(300, proc.kill)
        watchdog.start()
        try:
            yield Resident(proc, slots)
            proc.stdin.close()
            if proc.stdout.read(1) or proc.wait(timeout=15):
                raise RuntimeError('Unclean W4 layer shutdown')
        finally:
            watchdog.cancel()
            if proc.poll() is None:
                proc.kill()


def project(exe, label, frames):
    path = SUITE / ("1." + label)
    if isinstance(exe, Resident):
        proc, slots = exe
        index, k, n = slots[label]
    else:
        meta, _, _ = probe.checked_fixture(path, LAYERS + path.name)
        k, n = meta["k"], meta["n"]
    if not all(x.ndim == 2 and x.shape[1] == k and 0 < len(x) <= 128 and
               x.dtype == torch.bfloat16 and torch.isfinite(x).all() for x in frames):
        raise ValueError(f"Bad input: {label}")
    sizes = [len(x) for x in frames]
    if isinstance(exe, Resident):
        data = bytearray()
        for x in frames:
            proc.stdin.write(struct.pack('<HH', len(x), index) + probe.raw(x))
            proc.stdin.flush()
            part = proc.stdout.read(2 * n * len(x))
            if len(part) != 2 * n * len(x):
                raise RuntimeError(f'Short response from W4 layer: {label}')
            data.extend(part)
    else:
        request = b"".join(struct.pack("<I", len(x)) + probe.raw(x) for x in frames)
        p = subprocess.run([str(exe), str(path / probe.INPUT), "--stream", str(k), str(n)],
                           input=request, capture_output=True, timeout=100)
        if p.returncode or len(p.stdout) != 2 * n * sum(sizes):
            raise RuntimeError(f"{label} exited {p.returncode}: {p.stderr[-400:]}")
        data = p.stdout
    y = bf16(data, n)
    if not torch.isfinite(y).all():
        raise ValueError(f"Nonfinite projection: {label}")
    return y.split(sizes)


def rms(x, weight):
    h = x.float()
    return (h * torch.rsqrt(h.square().mean(-1, keepdim=True) + 1e-6) *
            (1 + weight.float())).to(x.dtype)


def error(x, ref):
    if x.shape != ref.shape or not torch.isfinite(x).all() or not torch.isfinite(ref).all():
        raise ValueError("Invalid comparison")
    d = x.float() - ref.float()
    rows = d.norm(dim=-1) / ref.float().norm(dim=-1).clamp_min(1e-12)
    return dict(relative_l2=float(d.norm() / ref.float().norm().clamp_min(1e-12)),
                max_abs=float(d.abs().max()), worst_token_relative_l2=float(rows.max()))


def references():
    if sha256(REFERENCE_ZIP.read_bytes()).hexdigest() != REFERENCE_FILE_SHA:
        raise ValueError("Unexpected CPU reference archive")
    with zipfile.ZipFile(REFERENCE_ZIP) as archive:
        if archive.testzip() is not None:
            raise ValueError("Corrupt CPU reference archive")
        meta = json.loads(archive.read("result.json"))
        if (meta["model_revision"], meta["raw_input_sha256"], meta["architecture"],
            meta["index"], meta["torch"], meta["transformers"]) != (
                probe.MS_REV, INPUT_SHA, "Qwen3_5DecoderLayer", 1, "2.10.0+metax3.8.4.1", "5.17.0"):
            raise ValueError("CPU reference metadata mismatch")
        refs = {}
        for pre in PREFIXES:
            data = archive.read(f"cpu{pre}.bf16")
            if len(data) != 8 * 5120 * 2 or sha256(data).hexdigest() != meta["runs"][f"cpu{pre}"]["sha256"]:
                raise ValueError(f"Bad CPU reference for prefix {pre}")
            refs[pre] = bf16(data, 5120)
        return refs


def assess(outputs, refs):
    results = {}
    for pre in PREFIXES:
        row = error(outputs[pre], refs[pre])
        row["passed"] = max(row["relative_l2"], row["worst_token_relative_l2"]) <= probe.LIMIT
        results[pre] = row
    return results


def delta_step(x, qkv, z, w, cache, chunk_size=64, conv4=False):
    # Keep only the three previous samples needed by the width-four convolution.
    history, state = cache if cache is not None else (qkv.new_zeros(3, 10240), None)
    window = torch.cat((history, qkv))
    weight = w["conv1d.weight"]
    if conv4:
        # Four taps per channel; accumulate in FP32 and round before SiLU just like conv1d.
        taps = window.float().unfold(0, 4, 1)
        conv = F.silu((taps * weight[:, 0].float()).sum(-1).to(window.dtype))
    else:
        conv = F.silu(F.conv1d(window.T[None], weight, groups=10240))[0].T
    q, k, v = [t.reshape(1, len(x), -1, 128) for t in conv.split((2048, 2048, 6144), -1)]
    a = F.linear(x, w["in_proj_a.weight"])
    b = F.linear(x, w["in_proj_b.weight"])
    g = -w["A_log"].float().exp() * F.softplus(a.float() + w["dt_bias"])
    rule = torch_chunk_gated_delta_rule if state is None else torch_recurrent_gated_delta_rule
    y, state = rule(q.repeat_interleave(3, 2), k.repeat_interleave(3, 2), v,
                    g=g[None], beta=b.sigmoid()[None], initial_state=state,
                    output_final_state=True, use_qk_l2norm_in_kernel=True,
                    **({"chunk_size": chunk_size} if state is None else {}))
    if state.shape != (1, 48, 128, 128) or not torch.isfinite(state).all():
        raise ValueError("Invalid recurrent state")
    y = y.float().reshape(-1, 128)
    y = (y * torch.rsqrt(y.square().mean(-1, keepdim=True) + 1e-6)).bfloat16()
    gated = ((y * w["norm.weight"]).reshape_as(z) * F.silu(z.float())).bfloat16()
    return gated, (window[-3:].clone(), state)


def run_state(args, chunk_size, conv4=False):
    cache = None
    gated = []
    for frame in args:
        y, cache = delta_step(*frame, cache, chunk_size, conv4)
        gated.append(y)
    return gated, cache


def signatures(result):
    return [sha256(probe.raw(t)).hexdigest() for group in result for t in group]


def prefill_chunk(prefix, chunk_size):
    # Crossing a chunk boundary changes the order of the FP32 state updates.
    return chunk_size if prefix <= chunk_size else 64


def project_inputs(exe, frames, w):
    x = [rms(h, w["input_layernorm"]) for h in frames]
    q, k, v, z = [project(exe, "linear_attn.in_proj_" + name, x) for name in "qkvz"]
    return [(h, torch.cat([a, b, c], dim=-1), gate, w) for h, a, b, c, gate in zip(x, q, k, v, z)]


def finish_layer(exe, frames, gated, w):
    attn = project(exe, "linear_attn.out_proj", gated)
    residual = [h + a for h, a in zip(frames, attn)]
    mlp = [rms(h, w["post_attention_layernorm"]) for h in residual]
    gate = project(exe, "mlp.gate_proj", mlp)
    up = project(exe, "mlp.up_proj", mlp)
    down = project(exe, "mlp.down_proj", [F.silu(g) * u for g, u in zip(gate, up)])
    return [r + d for r, d in zip(residual, down)]


@torch.inference_mode()
def step(exe, hidden, w, config, cache=None):
    """Prefill once or consume one new activation, with caller-owned state."""
    if (hidden.ndim != 2 or hidden.shape[1] != 5120 or hidden.dtype != torch.bfloat16
            or not 1 <= len(hidden) <= 128 or (cache is not None and len(hidden) != 1)):
        raise ValueError("Expected a BF16 prefill or one token with a cache")
    args, = project_inputs(exe, [hidden], w)
    gated, cache = delta_step(*args, cache, prefill_chunk(len(hidden), config[0]), config[1])
    output, = finish_layer(exe, [hidden], [gated], w)
    return output, cache, gated


@torch.inference_mode()
def batch_step(exe, requests, w):
    """One new token per active request. Only the stateless projections share rows."""
    if not 1 <= len(requests) <= 16:
        raise ValueError("Expected 1 to 16 independent decode requests")
    if any(h.shape != (1, 5120) or h.dtype != torch.bfloat16 or cache is None
           for h, cache in requests.values()):
        raise ValueError("Each request needs one BF16 token and a previous cache")
    hidden = torch.cat([h for h, _ in requests.values()])
    (x, qkv, z, _), = project_inputs(exe, [hidden], w)
    outputs, states = [], []
    for i, (_, cache) in enumerate(requests.values()):
        gate, state = delta_step(x[i:i+1], qkv[i:i+1], z[i:i+1], w, cache, conv4=True)
        outputs.append(gate)
        states.append(state)
    y, = finish_layer(exe, [hidden], [torch.cat(outputs)], w)
    return {key: (y[i:i+1], states[i], outputs[i]) for i, key in enumerate(requests)}


@torch.inference_mode()
def decode(exe, hidden, w, chunk_size=64, conv4=False, *, prefixes=PREFIXES, guard=True):
    if (not 4 < len(hidden) <= 128 or 4 not in prefixes or len(set(prefixes)) != len(prefixes) or
            any(type(p) is not int or not 1 <= p <= len(hidden) for p in prefixes)):
        raise ValueError("Invalid prefill schedule or missing cache control")
    frames, boundaries = [], []
    for pre in prefixes:
        start = len(frames)
        frames.extend(hidden.split([pre] + [1] * (len(hidden) - pre)))
        boundaries.append((start, len(frames)))
    projected = project_inputs(exe, frames, w)
    gated, states, cases = [], {}, {}
    for pre, (start, stop) in zip(prefixes, boundaries):
        args = projected[start:stop]
        size = prefill_chunk(pre, chunk_size) if guard else chunk_size
        values, cache = run_state(args, size, conv4)
        cases[pre] = (args, signatures((values, cache)))
        gated.extend(values)
        if pre == 4:
            reset, _ = delta_step(*args[1], None, chunk_size, conv4)
            lost = error(reset, values[1])
            if lost["relative_l2"] <= 2e-4:
                raise ValueError("The negative control cannot detect a lost cache")
        states[pre] = cases[pre][1][-2:]
    final = finish_layer(exe, frames, gated, w)
    return {pre: torch.cat(final[a:b]) for pre, (a, b) in zip(prefixes, boundaries)}, states, lost, cases


def difference(actual, expected):
    stats = error(actual, expected)
    if actual.ndim != 2:
        del stats["worst_token_relative_l2"]
    return dict(stats, changed=int((actual != expected).sum()), total=actual.numel(),
                byte_equal=probe.raw(actual) == probe.raw(expected))


@torch.inference_mode()
def compare(cases, size, conv4=False, incumbent=(64, False)):
    # Require byte equality at every downstream W4 input and both final caches.
    result = dict(chunk_size=size, conv4=conv4, incumbent=incumbent, accepted=False,
                  reason="correctness_failed", mismatches={})
    for pre, (args, expected) in cases.items():
        candidate = run_state(args, size, conv4)
        actual = signatures(candidate)
        if actual != expected:
            baseline = run_state(args, 64)
            if signatures(baseline) != expected:
                raise RuntimeError("Baseline changed during diagnosis")
            result.setdefault("differences", {})[pre] = {
                "gated": difference(torch.cat(candidate[0]), torch.cat(baseline[0])),
                "history": difference(candidate[1][0], baseline[1][0]),
                "recurrent": difference(candidate[1][1], baseline[1][1]),
            }
            result["mismatches"][pre] = [i for i, (a, b) in enumerate(zip(actual, expected)) if a != b]
    if result["mismatches"]:
        return result
    for side in ("baseline_us", "candidate_us"):
        result[side] = {str(pre): [] for pre in cases}
    pair = ((incumbent, "baseline_us"), ((size, conv4), "candidate_us"))
    for i in range(-1, 9):
        for pre, (args, _) in cases.items():
            for config, key in (pair[::-1] if i % 2 else pair):
                start = perf_counter_ns()
                run_state(args, *config)
                elapsed = (perf_counter_ns() - start) / 1000
                if i >= 0:
                    result[key][str(pre)].append(elapsed)
    result["reason"] = _judge(result)
    result["accepted"] = result["reason"] == "accepted"
    return result


def evaluate_choice(exe, hidden, weights, incumbent, choice, expected, folder, refs):
    """Run the same correctness, paired timing and confirmation gates for every proposer."""
    size, use_conv = choice
    outputs, states, cases = expected
    trial = compare(cases, size, use_conv, incumbent)
    if trial["mismatches"]:
        # Diagnostic only: never time or promote a non-identical candidate.
        alternate, _, _, _ = decode(exe, hidden, weights, size, use_conv)
        trial["layer_vs_baseline"] = {p: difference(alternate[p], outputs[p]) for p in PREFIXES}
        trial["layer_vs_cpu_reference"] = assess(alternate, refs)
        for p, tensor in alternate.items():
            (folder / f"chunk{size}_prefix{p}.bf16").write_bytes(probe.raw(tensor))
    elif trial["accepted"]:
        other, other_states, _, other_cases = decode(exe, hidden, weights, size, use_conv)
        trial["full_layer_repeat_equal"] = (states == other_states and all(
            probe.raw(other[k]) == probe.raw(outputs[k]) and cases[k][1] == other_cases[k][1]
            for k in PREFIXES))
        if trial["full_layer_repeat_equal"]:
            trial["recheck"] = compare(cases, size, use_conv, incumbent)
    trial["promoted"] = trial.get("recheck", {}).get("accepted", False)
    return trial


def passed_trial(t, choice, parent):
    if (type(t['chunk_size']) is not int or type(t['conv4']) is not bool or
            [t["chunk_size"], t["conv4"]] != choice or t["incumbent"] != parent):
        raise ValueError("Broken search history")
    reason = "correctness_failed"
    if not t["mismatches"]:
        for side in ("baseline_us", "candidate_us"):
            samples(t[side], PREFIXES)
        computed = dict(t)
        reason = _judge(computed)
        if computed != t:
            raise ValueError("Timing summary differs from raw samples")
    elif "baseline_us" in t or "candidate_us" in t:
        raise ValueError("Timed a non-identical candidate")
    if reason != t["reason"] or t["accepted"] is not (reason == "accepted"):
        raise ValueError("Inconsistent trial decision")
    return t["accepted"]


def verified_promotion(t, choice, parent):
    promote = False
    if passed_trial(t, choice, parent) and t.get("full_layer_repeat_equal") is True:
        if not isinstance(t.get("recheck"), dict):
            raise ValueError("Missing confirmation run")
        promote = passed_trial(t["recheck"], choice, parent)
    elif "recheck" in t:
        raise ValueError("Unexpected confirmation run")
    if promote is not t["promoted"]:
        raise ValueError("Invalid promotion")
    return promote


def verified_choice(folder, refs):
    """Replay recorded decisions without running GPU code or trusting the winner field."""
    evidence = json.loads((folder / "result.json").read_bytes())
    search = evidence["search"]
    if (search.get("complete") is not True or search["min_gain"] != MIN_GAIN or
            search["baseline"] != 64 or evidence["model_revision"] != probe.MS_REV or
            evidence["reference_sha256"] != REFERENCE_SHA or evidence["input_sha256"] != INPUT_SHA or
            evidence["relative_l2_limit"] != probe.LIMIT or evidence["numerical_gate_passed"] is not True or
            evidence["native_w4"] is not True or evidence["full_model"] is not False or
            evidence["contest_edge_verified"] is not False):
        raise ValueError("Incomplete or incompatible decoder evidence")
    outputs = {}
    for pre in PREFIXES:
        blob = (folder / f"prefix{pre}.bf16").read_bytes()
        if sha256(blob).hexdigest() != evidence["runs"][str(pre)]["sha256"]:
            raise ValueError("Saved output hash mismatch")
        outputs[pre] = bf16(blob, 5120)
    if not all(row["passed"] for row in assess(outputs, refs).values()):
        raise ValueError("Invalid baseline output")

    best = [64, False]
    if [t["chunk_size"] for t in search["trials"]] != [64, 8, 16, 32]:
        raise ValueError("Incomplete search history")
    for t in search["trials"]:
        if type(t["chunk_size"]) is not int or type(t["conv4"]) is not bool:
            raise ValueError("Invalid decoder options")
        choice = [t["chunk_size"], t["chunk_size"] == 64 or best[1]]
        if verified_promotion(t, choice, best):
            best = choice
    if best != [search["winner"], search["conv4"]]:
        raise ValueError("Unverified winner")
    return best, evidence


def benchmark_layer(exe, hidden, weights, config, expected, folder):
    """Measure complete decode calls, including all eight native processes."""
    prefixes = tuple(expected[0])
    report = dict(scope=f"Layer 1, prefixes {prefixes} together; includes fixture reads, process startup, IPC, "
                  "GPU projections, CPU state and checks; excludes one-time Python/model setup",
                  input_sha256=sha256(probe.raw(hidden)).hexdigest(), prefixes=list(prefixes),
                  chunks=[prefill_chunk(p, config[0]) for p in prefixes],
                  baseline_us={"all": []}, candidate_us={"all": []}, complete=False,
                  baseline=[64, False], candidate=config, warmup_pairs=1, min_gain=MIN_GAIN)
    pair = (([64, False], "baseline_us"), (config, "candidate_us"))
    for i in range(-1, 6):
        for choice, side in (pair[::-1] if i % 2 else pair):
            start = perf_counter_ns()
            outputs, states, _, cases = decode(exe, hidden, weights, *choice, prefixes=prefixes)
            elapsed = (perf_counter_ns() - start) / 1000
            for p in prefixes:
                if (probe.raw(outputs[p]) != probe.raw(expected[0][p]) or states[p] != expected[1][p]
                        or cases[p][1] != expected[2][p][1]):
                    raise ValueError(f"Layer benchmark mismatch: pair {i}, {side}, prefix {p}")
            if i >= 0:
                report[side]["all"].append(elapsed)
        print("verified pair", i + 1, flush=True)
        write_json(folder / "layer_timing.json", report)
    report["reason"] = _judge(report)
    report["complete"] = True
    write_json(folder / "layer_timing.json", report)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("exe", type=Path)
    parser.add_argument("fixture", type=Path)
    parser.add_argument("output", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--reuse", type=Path, help="Use a verified search folder and check exact outputs and caches")
    mode.add_argument("--search", action="store_true", help="Compare CPU convolution and prefill choices on actual W4 frames")
    parser.add_argument("--bench-layer", action="store_true", help="Time verified choice vs original layer")
    args = parser.parse_args()
    if args.bench_layer and not args.reuse:
        parser.error("--bench-layer needs --reuse")
    torch.set_num_threads(2)
    if args.output.exists():
        raise FileExistsError(args.output)
    args.exe = args.exe.resolve(strict=True)
    hidden = bf16((args.fixture / "hidden.bf16").read_bytes(), 5120)
    if sha256(probe.raw(hidden)).hexdigest() != INPUT_SHA:
        raise ValueError("Unexpected pinned input")
    refs = references()
    device, build = environment(args.exe)
    if "RTX 4060 Laptop" not in device:
        raise RuntimeError(f"Unexpected local device: {device}")
    report = {
        "device": device, "build": build, "torch": torch.__version__, "transformers": transformers.__version__,
        "reference_sha256": REFERENCE_SHA, "relative_l2_limit": probe.LIMIT,
        "model_revision": probe.MS_REV,
        "scope": "layer 1 linear attention plus MLP, native W4 projections, CPU state update",
        "native_w4": True,
        "full_model": False,
        "contest_edge_verified": False,
        "input_sha256": INPUT_SHA,
    }
    weights = parameters()
    config = [64, False]
    if args.reuse:
        config, saved = verified_choice(args.reuse, refs)
        if (any(saved[k] != report[k] for k in ("build", "torch", "transformers")) or
                saved["search"]["threads"] != torch.get_num_threads() or
                saved["device"].split(",")[0] != device.split(",")[0]):
            raise ValueError("Re-run search for this build or device")
        report["reused_search_sha256"] = sha256((args.reuse / "result.json").read_bytes()).hexdigest()
    report["applied"] = dict(chunk_size=config[0], conv4=config[1])
    outputs, states, lost, cases = decode(args.exe, hidden, weights, *config)
    if args.reuse:
        for p in PREFIXES:
            expected = saved["runs"][str(p)]
            if (sha256(probe.raw(outputs[p])).hexdigest() != expected["sha256"] or
                    states[p] != expected["state_sha256"]):
                raise ValueError(f"Replayed output or state changed for prefix {p}")
        report["exact_replay"] = True
    metrics = assess(outputs, refs)
    report["numerical_gate_passed"] = all(row["passed"] for row in metrics.values())
    args.output.mkdir(parents=True)
    report["runs"] = {}
    for prefix, value in outputs.items():
        data = probe.raw(value)
        (args.output / f"prefix{prefix}.bf16").write_bytes(data)
        report["runs"][str(prefix)] = {
            "sha256": sha256(data).hexdigest(),
            "shape": list(value.shape),
            "state_sha256": states[prefix],
            "vs_cpu_reference": metrics[prefix],
        }
    report["negative_cache_reset"] = lost
    write_json(args.output / "result.json", report)
    if not report["numerical_gate_passed"]:
        raise SystemExit("Decoder exceeded CPU reference tolerance")
    if args.bench_layer:
        benchmark_layer(args.exe, hidden, weights, config, (outputs, states, cases), args.output)
    if args.search:
        search = report["search"] = dict(scope="CPU state update only, including all token steps; no GPU or IPC timing",
            threads=torch.get_num_threads(), min_gain=MIN_GAIN, baseline=64, winner=64, trials=[])
        search.update(complete=False, conv4=False)
        # Start from the original kernel. Later trials compete against the verified incumbent.
        size = 1 << (max(cases) - 1).bit_length()
        candidates = [(64, True)]
        while size < 64:
            candidates.append((size, False))
            size *= 2
        for size, try_conv in candidates:
            incumbent = (search["winner"], search["conv4"])
            use_conv = try_conv or incumbent[1]
            trial = evaluate_choice(args.exe, hidden, weights, incumbent, (size, use_conv),
                                    (outputs, states, cases), args.output, refs)
            search["trials"].append(trial)
            if trial["promoted"]:
                search.update(winner=size, conv4=use_conv)
            print(size, use_conv, trial["reason"], trial.get("improvement"), trial["promoted"], flush=True)
            write_json(args.output / "result.json", report)
        search["complete"] = True
        write_json(args.output / "result.json", report)
        print("selected chunk size", search["winner"], "conv4", search["conv4"], flush=True)
    else:
        print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
