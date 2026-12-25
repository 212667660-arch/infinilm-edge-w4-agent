"""Compare separate QKV + Z against a joint W4 projection with contiguous outputs."""
import argparse
import json
from pathlib import Path

import torch

import edge_w4_probe as probe
from edge_w4_suite import LABELS, environment, invoke, samples
from fetch_qwen38 import digest
from mixed_awq import LAYERS, write_json
from w4_search import _judge

WIDTHS = (2048, 2048, 6144, 6144)


def pack(suite, folder, seed):
    columns = [[], [], []]
    references = {}
    for label, n in zip(LABELS, WIDTHS):
        info, data, reference = probe.checked_fixture(suite / label, LAYERS + label)
        if (info["k"], info["n"], info["seed"]) != (probe.K, n, seed):
            raise ValueError(f"Incompatible fixture: {label}")
        references[label] = reference
        offset = 0
        for column, rows, width in zip(columns, (probe.K, probe.K//probe.G, probe.K//probe.G),
                                       (n//2, n//2, n*2)):
            column.append(torch.frombuffer(bytearray(data[offset:offset+rows*width]),
                                           dtype=torch.uint8).reshape(rows, width))
            offset += rows * width
    with (folder / probe.INPUT).open("xb") as f:
        for column in columns:
            f.write(probe.raw(torch.cat(column, dim=1)))
        f.write(probe.raw(probe.inputs(probe.K, seed)))
    return references


def split(data):
    if len(data) != 2 * 2 * sum(probe.ROWS) * sum(WIDTHS):
        raise ValueError("Wrong paired output size")
    output = {side: {key: [] for key in LABELS[:4]} for side in ("baseline", "candidate")}
    flat = torch.frombuffer(bytearray(data), dtype=torch.bfloat16)
    offset = 0
    for m in probe.ROWS:
        for side in output.values():
            for keys, widths in ((LABELS[:3], WIDTHS[:3]), (LABELS[3:4], WIDTHS[3:])):
                count = m * sum(widths)
                block = flat[offset:offset+count].reshape(m, -1)
                for key, part in zip(keys, block.split(widths, dim=1)):
                    side[key].append(probe.raw(part))
                offset += count
    return {side: {k: b"".join(parts) for k, parts in rows.items()} for side, rows in output.items()}


def evaluate(exe, suite, folder, seed):
    folder.mkdir()
    refs = pack(suite, folder, seed)
    output = folder / "paired.bf16"
    raw = invoke(exe, folder, output.name, dict(k=probe.K, n=sum(WIDTHS)))
    trial = dict(seed=seed, accepted=False, fixture_sha256=digest(folder / probe.INPUT),
                 output_sha256=digest(output), checks={})
    for key in ("baseline_us", "candidate_us"):
        trial[key.replace("_us", "_median_us")] = samples(raw[key])
        trial[key] = raw[key]
    sides = split(output.read_bytes())
    for side, outputs in sides.items():
        trial["checks"][side] = [probe.score(outputs[key], refs[key], n, LAYERS + key)
                                 for key, n in zip(LABELS, WIDTHS)]
    if not all(c["all_passed"] for c in trial["checks"]["baseline"]):
        raise ValueError("Invalid QKV + Z baseline")
    trial["exact"] = sides["baseline"] == sides["candidate"]
    trial["different_elements"] = {
        key: int((torch.frombuffer(bytearray(a), dtype=torch.int16) !=
                  torch.frombuffer(bytearray(sides["candidate"][key]), dtype=torch.int16)).sum())
        for key, a in sides["baseline"].items()}
    trial["reason"] = _judge(trial) if trial["exact"] else "correctness_failed"
    trial["accepted"] = trial["reason"] == "accepted"
    write_json(folder / "result.json", trial)
    return trial


def compare(exe, suites, root):
    exe = exe.resolve(strict=True)
    seeds = [json.loads((s / "summary.json").read_bytes())["seed"] for s in suites]
    if len(seeds) != 2 or len(set(seeds)) != 2:
        raise ValueError("Two independent seeds required")
    root.mkdir(parents=True)
    device, build = environment(exe)
    report = dict(device=device, build=build,
        model_revision=probe.MS_REV, baseline="qkv_plus_z", candidate="qkvz_contiguous",
        winner="qkv_plus_z", scope="W4Execution only, including output split and contiguous copies",
        full_model=False, contest_edge_verified=False, warmup=10, rounds=9, repeats=20, trials=[])
    for suite, seed in zip(suites, seeds):
        trial = evaluate(exe, suite, root / str(seed), seed)
        report["trials"].append(trial)
        print(seed, trial["reason"], trial["exact"], trial.get("latency_reduction"), flush=True)
    if all(t["accepted"] for t in report["trials"]):
        report["winner"] = report["candidate"]
    write_json(root / "summary.json", report)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("exe", type=Path)
    p.add_argument("suites", type=Path, nargs=2)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    torch.set_num_threads(2)
    print(compare(args.exe, args.suites, args.output)["winner"])
