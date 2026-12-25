"""Run Qwen's AWQ launch proposals inside the existing C500 inference process."""
import hashlib
import importlib.util
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import torch

import agent_loop
import c500_awq as awq
import qwen_agent
import w4_search


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_candidate(path, block, original):
    """Only import the original benchmark with a single allowed launch edit."""
    launch = qwen_agent.LAUNCH
    if block not in qwen_agent.OPTIONS["block"] or original.count(launch) != 1:
        raise ValueError("unexpected block size or baseline")
    code = path.read_text(encoding="utf-8")
    for warps in qwen_agent.OPTIONS["num_warps"]:
        replacement = launch[:-1] + f", num_warps={warps})"
        if path.stem == f"triton_{block}_w{warps}" and code == original.replace(launch, replacement):
            spec = importlib.util.spec_from_file_location(path.stem, path)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            return module.fused
    raise ValueError("unexpected candidate source")


@torch.inference_mode()
def run(context, awq_file, generate, out, rounds=2, reference_file=None):
    """Use a fresh output directory. The caller owns the model and generate(prompt)."""
    path, out = Path(awq_file), Path(out)
    reference = Path(reference_file) if reference_file else path.with_name("reference.json")
    source = Path(awq.__file__)
    original = source.read_text(encoding="utf-8")
    check = json.loads(reference.read_text(encoding="utf-8"))
    (w, z, s, _), ref = awq.load_projection(path)
    hashes = {"fp32": awq.sha(ref), "bf16": awq.sha(ref.bfloat16())}
    if (check["ct_exact"] is not True or check["shape"] != list(ref.shape)
            or check["projection"] != "model.language_model.layers.3.self_attn.k_proj"
            or any(check[k]["sha256"] != h for k, h in hashes.items())):
        raise ValueError("decoded AWQ weights differ from the CT projection reference")
    torch.testing.assert_close(awq.fused(w, z, s, 1024).cpu(), ref.bfloat16(), rtol=0, atol=0)
    files = [path, reference, source, Path(__file__), Path(qwen_agent.__file__),
             Path(w4_search.__file__), Path(agent_loop.__file__)]
    env = dict(
        started=datetime.now(timezone.utc).isoformat(), device=torch.cuda.get_device_name(),
        python=sys.version, torch=str(torch.__version__), triton=awq.triton.__version__,
        projection=check["projection"], shape=list(ref.shape), group_size=128,
        rows=awq.ROWS, rounds=awq.ROUNDS, repeats=awq.REPEATS, warmup=awq.WARMUP,
        proposal_rounds=rounds, min_gain=awq.MIN_GAIN, max_relative_l2=awq.MAX_L2,
        decoded_sha256=hashes, context_sha256=hashlib.sha256(context.encode("utf-8")).hexdigest(),
        sha256={p.name: _sha(p) for p in files}, evaluations=[])

    def baseline(x):
        return x @ awq.fused(w, z, s, 1024)

    def evaluate(candidate_path, block):
        # The reference experiment already consumed seed and seed + 1.
        seed = check["seed"] + 2 + len(env["evaluations"])
        trial = dict(name=candidate_path.stem, seed=seed, block=block, exact=False,
                     sha256=_sha(candidate_path), stage="load", checks={})
        env["evaluations"].append(trial)
        try:
            fused = _load_candidate(candidate_path, block, original)

            def candidate(x):
                return x @ fused(w, z, s, block)

            trial["stage"] = "weights"
            decoded = fused(w, z, s, block).cpu()
            trial["decoded_sha256"] = awq.sha(decoded)
            torch.testing.assert_close(decoded, ref.bfloat16(), rtol=0, atol=0)
            trial["stage"] = "outputs"
            gen = torch.Generator().manual_seed(seed)
            inputs = {}
            for m in awq.ROWS:
                x = torch.randn((m, ref.size(0)), device="cpu", dtype=torch.float32, generator=gen).bfloat16()
                expected = x.float() @ ref
                gpu_x = inputs[str(m)] = x.cuda()
                old, new = baseline(gpu_x).cpu(), candidate(gpu_x).cpu()
                err = float((old.float() - expected).norm() / expected.norm())
                if not err < awq.MAX_L2:
                    raise ValueError(f"baseline relative L2 {err} for {m} rows")
                trial["checks"][str(m)] = dict(input_sha256=awq.sha(x), baseline_sha256=awq.sha(old),
                                               candidate_sha256=awq.sha(new), relative_l2=err)
                torch.testing.assert_close(new, old, rtol=0, atol=0)
            trial.update(exact=True, stage="performance")
            result = awq.paired(baseline, candidate, inputs)
            trial.update(stage="complete", reason=result["reason"])
            print("TUNE", candidate_path.stem, seed, result["reason"], result["candidate_median_us"], flush=True)
            return dict(result, exact=True, seed=seed)
        except Exception as exc:
            trial["error"] = str(exc)[:1000]
            raise

    report = qwen_agent.run(generate, evaluate, context, out, rounds, source=source)
    env.update(winner=report["winner"], finished=datetime.now(timezone.utc).isoformat(),
               result_sha256=_sha(out / "result.json"))
    with (out / "environment.json").open("x", encoding="utf-8") as handle:
        json.dump(env, handle, indent=2, allow_nan=False)
    print("TUNE_RESULT", report["winner"], env["result_sha256"], flush=True)
    return report
