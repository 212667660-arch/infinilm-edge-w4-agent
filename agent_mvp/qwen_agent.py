"""Tune the C500 AWQ projection with model proposals and measured feedback."""
import difflib
import hashlib
import json
import math
import shutil
from pathlib import Path
from statistics import median

if __package__:
    from .agent_loop import AgentLoop
    from .w4_search import MIN_GAIN, _judge
else:
    from agent_loop import AgentLoop
    from w4_search import MIN_GAIN, _judge

SOURCE = Path(__file__).with_name("c500_awq.py")
LAUNCH = "_unpack[(k * n // block,)](w, z, s, out, n, block)"
OPTIONS = {"block": [256, 512, 1024, 2048, 4096], "num_warps": [1, 2, 4, 8]}
ROWS = ("1", "16", "128")
BASELINE = "triton_1024"


def context(repo, evidence, source=None):
    """Build on the source checkout, then transfer this string to the GPU worker."""
    folder = Path(repo) / "csrc/layers/quantization"
    awq = (folder / "awq.cpp").read_text(encoding="utf-8").splitlines()
    marlin = (folder / "w4_marlin_adapter.cpp").read_text(encoding="utf-8").splitlines()
    layout = [s.strip() for s in awq if 'descs.push_back({"q' in s or 'descs.push_back({"scales"' in s]
    guard = [s.strip() for s in marlin if "W4 Marlin requires NVIDIA" in s]
    if len(layout) != 3 or len(guard) != 1:
        raise ValueError("check upstream AWQ layout and Marlin device guard")
    src = Path(source or SOURCE).read_bytes()
    data = Path(evidence).read_bytes()
    record = json.loads(data)
    final = record["final"]
    if (record["sha256"]["c500_awq.py"] != hashlib.sha256(src).hexdigest()
            or record["winner"] != BASELINE or final["name"] != BASELINE
            or not final["accepted"] or not final["exact"]):
        raise ValueError("evidence does not match the verified Triton baseline")
    code = src.decode("utf-8")
    kernel = code[code.index("@triton.jit"):code.index("def torch_decode")].strip()
    times = {t["name"]: round(median(t["unpack_us"]), 3) for t in record["attempts"]
             if t.get("exact") and t["name"].startswith("triton_")}
    return "\n".join([
        f"Qwen3.8-27B W4 {record['projection']}, K,N={record['shape']}, "
        f"group={record['group_size']}, {record['device']}.",
        "InfiniLM awq.cpp and w4_marlin_adapter.cpp:", *layout, *guard,
        "Standalone Triton C500 kernel from c500_awq.py:", kernel,
        f"Measured unpack medians (us, default warps): {times}.",
        f"Baseline block=1024, default warps, rechecked unpack {median(final['unpack_us']):.3f} us, "
        f"unpack + BF16 matmul (rows to us) {final['candidate_median_us']}.",
        f"Evidence SHA256 {hashlib.sha256(data).hexdigest()}",
    ])


def _unique(pairs):
    if len(pairs) != len(dict(pairs)):
        raise ValueError("duplicate key")
    return dict(pairs)


def _proposal(text):
    if not isinstance(text, str) or len(text) > 256:
        raise ValueError("expected a short JSON object")
    obj = json.loads(text, object_pairs_hook=_unique)
    if (not isinstance(obj, dict) or obj.keys() != OPTIONS.keys()
            or any(type(v) is not int or v not in OPTIONS[k] for k, v in obj.items())):
        raise ValueError("expected exactly two allowed integer parameters")
    return obj


def _measure(evaluate, path, block, previous_seed=None):
    """Recompute acceptance from the evaluator's samples, ignoring reported scores."""
    try:
        raw = evaluate(path, block)
        if raw.get("exact") is not True:
            return dict(accepted=False, exact=False, reason="correctness_failed")
        if previous_seed is not None and raw.get("seed") == previous_seed:
            return dict(accepted=False, reason="reused_seed")
        result = {"exact": True, "seed": raw.get("seed")}
        for key in ("baseline_us", "candidate_us"):
            rows = raw[key]
            if set(rows) != set(ROWS) or any(
                    len(group) != 9 or any(type(x) not in (int, float) or not math.isfinite(x)
                                           or x <= 0 for x in group) for group in rows.values()):
                raise ValueError(f"invalid {key} samples")
            result[key] = rows
        result["reason"] = _judge(result)
        result["accepted"] = result["reason"] == "accepted"
        json.dumps(result, allow_nan=False)
        return result
    except Exception as exc:
        return dict(accepted=False, reason="evaluation_failed", error=str(exc)[:500])


def run(generate, evaluate, context, output, rounds=2, source=None):
    """Call generate(prompt) and evaluate(candidate_path, block) with fresh inputs per call."""
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError(f"expected empty output directory: {out}")
    baseline = out / "baseline.py"
    shutil.copyfile(source or SOURCE, baseline)
    original = baseline.read_text(encoding="utf-8")
    report = dict(baseline=BASELINE, winner=BASELINE, attempts=[], final=None, min_gain=MIN_GAIN,
                  source_sha256=hashlib.sha256(baseline.read_bytes()).hexdigest())
    feedback = []
    seen = set()
    for _ in range(rounds):
        prompt = (f"{context}\nMinimize unpack + matmul latency with exact outputs. "
                  f"Target speedup >= {MIN_GAIN:.0%}, no row regression > {MIN_GAIN:.0%}.\n"
                  f"Previous trials: {json.dumps(feedback)}\n"
                  f"Choose an untried combination from {json.dumps(OPTIONS)}. "
                  "Return only one JSON object with two integer fields block and num_warps. "
                  "No markdown, code or explanation.")
        trial = dict(prompt=prompt, accepted=False)
        report["attempts"].append(trial)
        stage = "generation"
        try:
            text = generate(prompt)
            stage = "proposal"
            trial["response"] = text[:1000] if isinstance(text, str) else None
            params = _proposal(text)
            trial.update(params)
            block, warps = params["block"], params["num_warps"]
            if (block, warps) in seen:
                raise ValueError("repeated combination")
            seen.add((block, warps))
            stage = "patch"
            name = trial["name"] = f"triton_{block}_w{warps}"
            path = out / f"{name}.py"
            shutil.copyfile(baseline, path)
            change = dict(path=path.name, old=LAUNCH, new=LAUNCH[:-1] + f", num_warps={warps})")
            AgentLoop._apply_patch(out, {"changes": [change]})
            lines = path.read_text(encoding="utf-8").splitlines(True)
            diff = difflib.unified_diff(original.splitlines(True), lines, baseline.name, path.name)
            path.with_suffix(".diff").write_text("".join(diff), encoding="utf-8")
            trial.update(_measure(evaluate, path, block))
        except Exception as exc:
            trial.update(reason=stage + "_failed", error=str(exc)[:500])
            if stage == "generation":
                break
        feedback.append({k: trial[k] for k in ("block", "num_warps", "reason", "improvement",
                                               "baseline_median_us", "candidate_median_us") if k in trial})
    eligible = [t for t in report["attempts"] if t["accepted"]]
    if eligible:
        best = max(eligible, key=lambda t: t["improvement"])
        final = report["final"] = {k: best[k] for k in ("name", "block", "num_warps")}
        final.update(_measure(evaluate, out / (best["name"] + ".py"), best["block"], best["seed"]))
        if final["accepted"]:
            report["winner"] = best["name"]
    with (out / "result.json").open("x", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2, allow_nan=False)
    return report
