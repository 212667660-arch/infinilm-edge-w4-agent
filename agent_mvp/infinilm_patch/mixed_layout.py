"""Windows/MSVC TP=1 CPU metadata check for the pinned mixed text configuration.

Run `python -B agent_mvp/infinilm_patch/mixed_layout.py` with the same dependencies
as native_verify.py, plus the two saved safetensors headers and mixed_slot_plan.
No checkpoint payload, model constructor, device operation or W4 kernel is used.
"""
from argparse import ArgumentParser
from hashlib import sha256
import json
from math import prod
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

import native_verify as native
from mixed_verify import HERE, PATCH, PIN, REPO, git, require
import mixed_awq as mix

OUT = mix.HERE / "artifacts/mixed_awq"
CONFIG = OUT / "config.json"
SRC = HERE / "mixed_layout.cpp"


def isolate_layout(work):
    """Keep the upstream descriptor, split, and state tree method bodies verbatim."""
    native.isolate_cpu(work)

    def extract(source, start, stop):
        i = source.index(start)
        return source[i:source.index(stop, i)]

    dense = git(REPO, "show", f"{PIN}:csrc/layers/quantization/none_quantization.cpp").decode()
    weights = git(REPO, "show", f"{PIN}:csrc/weights/weights.cpp").decode()
    parts = [
        '#include "layers/quantization/none_quantization.hpp"\nnamespace infinilm::quantization {\n',
        extract(dense, "NoneQuantization::NoneQuantization()", "void NoneQuantization::set_weight_layout("),
        extract(dense, "std::vector<SplitParam> NoneQuantization::split_params(",
                "std::shared_ptr<BaseQuantization> NoneQuantization::process_weights_after_loading("),
        "}\nnamespace infinilm::weights {\n",
        extract(weights, "Tensor ModelWeights::bind_weight(", "Weight &ModelWeights::resolve("), "}\n",
    ]
    with (work / "host.cpp").open("a", encoding="utf-8") as f:
        f.writelines(parts)


def build(work, selected):
    require(git(REPO, "rev-parse", "HEAD").decode().strip() == PIN
            and not git(REPO, "status", "--porcelain", "--", "csrc"), f"Expected clean csrc at {PIN}")
    core, pins = native.pinned_core(selected)
    src = work / "csrc"
    shutil.copytree(REPO / "csrc", src)
    git(work, "init", "-q")
    git(work, "apply", "--whitespace=error", str(PATCH))
    require((src / "config/qwen35_w4.hpp").is_file(), "Missing patched routing header")
    isolate_layout(work)
    base = Path(os.environ["ProgramFiles(x86)"])
    kits = base / "Windows Kits/10"
    sdk = max((kits / "Lib").glob("10.*")).name
    vs = max((base / "Microsoft Visual Studio/2022/BuildTools/VC/Tools/MSVC").glob("14.*"))
    tools = vs / "bin/Hostx64/x64"
    libs = [vs / "lib/x64", kits / "Lib" / sdk / "ucrt/x64", kits / "Lib" / sdk / "um/x64"]
    env = dict(os.environ, LIB=os.pathsep.join(map(str, libs)), PATH=str(tools) + os.pathsep + os.environ["PATH"])
    inc = [vs / "include", *(kits / "Include" / sdk / sub for sub in ("ucrt", "um", "shared")),
           src, REPO / "third_party/json/single_include", REPO / "third_party/spdlog/include",
           *native.headers(work, core)]
    units = [src / s for s in native.SOURCES[:4]] + [work / "host.cpp", SRC]
    exe = work / "mixed_layout.exe"
    subprocess.run([tools / "cl.exe", "/nologo", "/EHsc", "/std:c++17", "/utf-8", "/bigobj",
                    "/MP2", "/Fe:" + str(exe), *("/I" + str(path) for path in inc), *units],
                   cwd=work, env=env, check=True)
    return exe, dict(msvc=vs.name, windows_sdk=sdk, cpp_standard=17, pins=pins,
                     compiled_units=[p.name for p in units], host_sha256=mix.digest(work / "host.cpp"),
                     throwing_stubs=["W4Execution::prepare", "BaseQuantization::forward_allreduce",
                                     "NoneQuantization::forward", "NoneQuantization::process_weights_after_loading"])


def reference():
    folder = mix.PLAN.parent
    cfg, rows = mix.prepare(folder)
    require(json.loads(CONFIG.read_bytes()) == cfg, "Converted config differs from the pinned route plan")
    plan = json.loads(mix.PLAN.read_bytes())
    require(mix.digest(mix.AUDIT) == plan["layout_report_sha256"] == mix.AUDIT_SHA, "C500 report drift")
    audit = json.loads(mix.AUDIT.read_bytes())
    modules = {m["prefix"]: m for m in audit["success"]}
    require(len(modules) == len(audit["success"]) == 346 and not audit["failed"]
            and audit["summary"]["all_ok"], "Incomplete C500 audit")
    headers = {}
    for name in {row["shard"] for row in rows}:
        path = folder / (name + ".header")
        raw = path.read_bytes()
        require(sha256(raw).hexdigest() == plan["hashes"][path.name]
                and int.from_bytes(raw[:8], "little") == len(raw) - 8, f"Header drift: {path.name}")
        headers[name] = json.loads(raw[8:])

    # No output dtype is recorded in the C500 JSON. Use CT field dtypes and
    # the raw AWQ contract instead; the JSON independently gives the shapes.
    expected, qkv_offsets = {}, {}
    for row in rows:
        key, shape = row["source"], row["shape"]
        header = headers[row["shard"]]
        targets = {}
        if row["route"] == "BF16":
            require(header[key]["dtype"] == "BF16" and header[key]["shape"] == shape, key)
            if key.endswith(".in_proj_qkv.weight"):
                # This single dense QKV uses the same widths as the 47 audited W4 QKVs.
                require(shape == [10240, 5120], key)
                for part, width in zip("qkv", (2048, 2048, 6144)):
                    targets[key.replace("qkv.weight", part + ".weight")] = ("BF16", [width, shape[1]])
            else:
                targets[key] = ("BF16", shape)
        else:
            n, k = shape
            fields = {"_packed": ("I32", [n, k // 8]), "_zero_point": ("I32", [n // 8, k // 128]),
                      "_scale": ("BF16", [n, k // 128]), "_shape": ("I64", [2])}
            for tail, (dtype, dims) in fields.items():
                field = header[key + tail]
                require(field["dtype"] == dtype and field["shape"] == dims, key + tail)
            module = modules.pop(key.removesuffix(".weight"))
            require(module["ct_shape"] == shape and module["group_size"] == 128
                    and Path(module["source_file"]).name == row["shard"], key)
            offset = 0
            for part in module["parts"]:
                start, stop = part["range"]
                require(part["exact"] and offset == start < stop <= n and part["shape"] == [k, stop - start], key)
                offset = stop
                for name, tail in (("qweight", "_packed"), ("qzeros", "_zero_point"), ("scales", "_scale")):
                    target = part["name"] + "." + name
                    targets[target] = (header[key + tail]["dtype"], part["raw_shapes"][name])
                    if key.endswith(".in_proj_qkv.weight"):
                        qkv_offsets[target] = start * 2 if name == "scales" else start // 8 * 4
            require(offset == n, key)
        require(list(targets) == row["target_keys"] and not expected.keys() & targets.keys(), key)
        expected.update(targets)
    require(not modules and len(expected) == 1827, "Missing outputs")
    return expected, plan, qkv_offsets


def compare(state, expected):
    require(state.keys() == expected.keys(), f"Key differences: {state.keys() ^ expected.keys()}")
    total = 0
    for key, (dtype, shape) in expected.items():
        actual = state[key]
        size = prod(shape) * {"I32": 4, "BF16": 2}[dtype]
        require((actual["dtype"], actual["shape"], actual["bytes"]) == (dtype, shape, size),
                f"{key}: expected {dtype} {shape}, got {actual}")
        total += size
    return total


def run(work, core):
    expected, plan, qkv_offsets = reference()
    exe, compilation = build(work, core)

    def probe(config):
        return json.loads(subprocess.check_output([exe], cwd=work, input=json.dumps(config).encode()))

    cfg = json.loads(CONFIG.read_bytes())
    counts = probe(cfg)
    state = counts.pop("state")
    total = compare(state, expected)
    require(len(qkv_offsets) == 423 and all(state[k]["offset_bytes"] == v for k, v in qkv_offsets.items()),
            "Raw W4 QKV offsets differ from C500 ranges")
    require(counts == dict(awq_keys=1320, dense_linear_keys=153, config_derived_non_linear_keys=354,
                           awq_split_views=801, dense_split_views=53), "Unexpected native coverage")

    # Valid native layouts for the wrong checkpoint must fail the independent comparison.
    changes = ["omit_layer1_w4_z", "increase_mlp_width"]
    for case in changes:
        other = json.loads(CONFIG.read_bytes())
        if case == changes[0]:
            other["quantization_config"]["qwen35_w4_modules"].remove(mix.LAYERS + "1.linear_attn.in_proj_z")
        else:
            other["text_config"]["intermediate_size"] += 128
        changed = probe(other)["state"]
        try:
            compare(changed, expected)
        except ValueError:
            continue
        raise RuntimeError("Accepted layout drift: " + case)

    examples = ["0.linear_attn.in_proj_k.weight", "1.linear_attn.in_proj_v.qzeros",
                "1.mlp.up_proj.qweight", "3.self_attn.v_proj.weight"]
    return dict(
        scope="CPU TP=1 metadata only, manually assembled text binding tree; no tensor storage",
        native="Qwen35W4Routes, AWQ/NoneQuantization get_param_layout and split_params, TensorImpl::narrow, "
               "ModelWeights bind, state_dict and state_required_keys",
        derived="Layer geometry, names, split ranges and non-linear weights reconstructed from config. "
                "C500 provides AWQ shapes and QKV ranges; dtypes checked against CT headers and AWQ convention.",
        command="python -B agent_mvp/infinilm_patch/mixed_layout.py", upstream=PIN, build=compilation,
        revision=plan["revision"], patch_sha256=mix.digest(PATCH), config_sha256=mix.digest(CONFIG),
        probe_sha256=mix.digest(SRC), script_sha256=mix.digest(Path(__file__)),
        plan_sha256=mix.PLAN_SHA, source_sha256=plan["hashes"], c500_report_sha256=mix.AUDIT_SHA,
        source_slots=plan["slots"], c500_modules=plan["quantized"], c500_qkv_offsets_matched=len(qkv_offsets),
        metadata_keys_matched=len(state), logical_payload_bytes=total, **counts,
        state_metadata_sha256=sha256(json.dumps(state, sort_keys=True, separators=(",", ":")).encode()).hexdigest(),
        examples={mix.LAYERS + k: state[mix.LAYERS + k] for k in examples}, mismatches_detected=changes,
        engine_linked=False, model_constructed=False, weights_loaded=False, payload_hashes_recomputed=False,
        w4_forward=False, edge_verified=False)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--core", type=Path)
    native.torch.set_num_threads(1)
    with tempfile.TemporaryDirectory(prefix="mixed-layout-") as tmp:
        result = run(Path(tmp), parser.parse_args().core)
    mix.write_json(OUT / "layout.json", result)
    print(json.dumps(result, indent=2))
