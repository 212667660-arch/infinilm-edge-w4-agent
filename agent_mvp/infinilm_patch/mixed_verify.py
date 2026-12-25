"""Offline C++17 routing test for the pinned Qwen3.5 mixed AWQ patch.

Run: python -B agent_mvp/infinilm_patch/mixed_verify.py
Add --compile-units to compile (not link) the four changed engine translation
units with the pinned InfiniCore headers and dependencies of native_verify.py.
The default test requires only git, a C++17 compiler and the metadata fixture.
All generated source, objects and executables live in a temporary directory.
"""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
REPO = ROOT / "InfiniLM"
PATCH = HERE / "qwen35_mixed.patch"
PIN = "a9bb25572831ecc299b6f3c8af178f4e62970c8f"
META = ROOT / "_review_build/ms-687c9f99"
PREFIX = "model.language_model.layers."
UNITS = ("layers/mlp/mlp.cpp", "models/qwen3_5/qwen3_5_for_causal_lm.cpp",
         "models/qwen3_5/qwen3_5_attention.cpp", "models/qwen3_next/qwen3_next_gated_deltanet.cpp")

MAIN = r'''
#include "config/qwen35_w4.hpp"
#include <iostream>
using nlohmann::json;
using infinilm::config::Qwen35W4Routes;
int main() {
    json input, results = json::array();
    std::cin >> input;
    auto types = input.at("types").get<std::vector<std::string>>();
    for (const auto &cfg : input.at("cases")) {
        try {
            Qwen35W4Routes plan(cfg, types);
            json modules = json::array();
            for (std::size_t i = 0; i < types.size(); ++i) {
                const auto emit = [&](const char *name, bool legacy = true) {
                    if (plan.use_global(i, name, legacy)) {
                        modules.push_back("model.language_model.layers." + std::to_string(i) + "." + name);
                    }
                };
                emit("mlp.gate_proj"); emit("mlp.up_proj"); emit("mlp.down_proj");
                if (types[i] == "linear_attention") {
                    emit("linear_attn.in_proj_qkv"); emit("linear_attn.in_proj_z", false);
                    emit("linear_attn.out_proj");
                } else {
                    emit("self_attn.q_proj"); emit("self_attn.k_proj");
                    emit("self_attn.v_proj"); emit("self_attn.o_proj");
                }
            }
            results.push_back({{"active", plan.active()}, {"global", modules}});
        } catch (const std::invalid_argument &e) {
            results.push_back({{"rejected", e.what()}});
        }
    }
    std::cout << results.dump();
}
'''


def require(condition, message):
    if not condition:
        raise ValueError(message)


def git(root, *args):
    return subprocess.check_output(["git", *args], cwd=root)


def compile_test(work, args):
    require(git(REPO, "rev-parse", "HEAD").decode().strip() == PIN
            and not git(REPO, "status", "--porcelain", "--", "csrc"),
            f"Expected a clean InfiniLM csrc at {PIN}")
    git(REPO, "apply", "--check", "--whitespace=error", str(PATCH))
    shutil.copytree(REPO / "csrc", work / "csrc")
    git(work, "init", "-q")
    git(work, "apply", "--whitespace=error", str(PATCH))
    require((work / "csrc/config/qwen35_w4.hpp").is_file()
            and all(b"projection_quantization(" in (work / "csrc" / unit).read_bytes()
                    or b"prepare_qwen35_w4(" in (work / "csrc" / unit).read_bytes() for unit in UNITS),
            "Git skipped mixed routing changes")
    (work / "routing.cpp").write_text(MAIN, encoding="utf-8")
    includes = [work / "csrc", REPO / "third_party/json/single_include"]
    env = os.environ.copy()
    windows = os.name == "nt"
    if windows:
        kits = Path(os.environ["ProgramFiles(x86)"]) / "Windows Kits/10"
        sdk = max((kits / "Lib").glob("10.*")).name
        vs = max((Path(os.environ["ProgramFiles(x86)"]) /
                  "Microsoft Visual Studio/2022/BuildTools/VC/Tools/MSVC").glob("14.*"))
        tools = vs / "bin/Hostx64/x64"
        libs = [vs / "lib/x64", kits / "Lib" / sdk / "ucrt/x64", kits / "Lib" / sdk / "um/x64"]
        env.update(LIB=os.pathsep.join(map(str, libs)), PATH=str(tools) + os.pathsep + env["PATH"])
        includes += [vs / "include", *(kits / "Include" / sdk / sub for sub in ("ucrt", "um", "shared"))]
        cmd = [tools / "cl.exe", "/nologo", "/EHsc", "/std:c++17", "/utf-8", "/bigobj"]
        flag, ext, compiler = "/I", ".obj", "MSVC " + vs.name
    else:
        compiler = os.environ.get("CXX", "c++")
        cmd, flag, ext = [compiler, "-std=c++17"], "-I", ".o"

    def build(*arguments):
        proc = subprocess.run([*cmd, *(flag + str(path) for path in includes), *arguments],
                              env=env, cwd=work, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        if proc.returncode:
            raise RuntimeError(proc.stdout.decode(errors="replace"))

    build("routing.cpp", *([] if windows else ["-o", "routing"]))
    result = dict(compiler=compiler, compiled_units={}, engine_linked=False)
    if args.compile_units:
        import native_verify as native
        core, result["pins"] = native.pinned_core(args.core)
        native.OPS = [*native.OPS, "silu_and_mul", "embedding"]
        includes += [REPO / "third_party/spdlog/include", *native.headers(work, core)]
        build(*(["/c", "/MP2"] if windows else ["-c"]), *(work / "csrc" / u for u in UNITS))
        result["compiled_units"] = {u: (work / (Path(u).stem + ext)).stat().st_size for u in UNITS}
    return work / ("routing.exe" if windows else "routing"), result


def check(exe, args):
    plan = json.loads((args.meta / "mixed_slot_plan.json").read_bytes())
    metadata = []
    for name in ("config.json", "model.safetensors.index.json"):
        raw = (args.meta / name).read_bytes()
        require(sha256(raw).hexdigest() == plan["hashes"][name], f"Metadata drift: {name}")
        metadata.append(json.loads(raw))
    cfg, index = metadata
    types = cfg["text_config"]["layer_types"]
    expected = sorted(key.removesuffix(".weight_packed") for key in index["weight_map"]
                      if key.startswith(PREFIX) and key.endswith(".weight_packed"))
    require(len(types) == 64 and len(expected) == 346, "Expected the 64-layer W4 G128 checkpoint")
    manifest = "qwen35_w4_modules"
    method = dict(quant_method="awq", version="GEMM", zero_point=True, bits=4, group_size=128)
    legacy = dict(model_type="qwen3_5", quantization_config=method)

    def case(names, **changes):
        return dict(legacy, quantization_config={**method, manifest: names, **changes})

    valid = json.loads(args.config.read_bytes()) if args.config else case(expected)
    if args.config:
        text = valid.get("text_config", {})
        require(valid.get("layer_types", text.get("layer_types")) == types
                and valid.get("num_hidden_layers", text.get("num_hidden_layers")) == len(types),
                "Converted config does not describe the same 64 layers")
        require(valid.get("vision_config") is None,
                "Remove vision_config for text-only loading: InfiniLM would instantiate extra weights")
    other = [PREFIX + "0.linear_attn.in_proj_z", PREFIX + "1.mlp.down_proj",
             *(PREFIX + f"3.self_attn.{part}_proj" for part in "qkv")]
    bad = [case(None), case([]), case("invalid"), case([False]), case([expected[0], expected[0]]),
           case([expected[0] + ".weight"]), case([PREFIX + "1.linear_attn"]),
           case([PREFIX + "1.linear_attn.in_proj_a"]), case([PREFIX + "1.linear_attn.in_proj_q"]),
           case([PREFIX + "64.mlp.down_proj"]), case([PREFIX + "0.self_attn.o_proj"]),
           case([PREFIX + "3.linear_attn.out_proj"]), case([PREFIX + "3.self_attn.k_proj"]),
           case([PREFIX + "1.mlp.up_proj"]), case([PREFIX + "1.mlp.gate_proj"]),
           case(other, bits=8), case(other, w_bit=3), case(other, group_size=64),
           case(other, q_group_size=32), case(other, zero_point=False), case(other, version="GEMV"),
           case(other, quant_method="gptq"), case(other, ignore=[]), case(other, quantize_in_proj_z=True),
           dict(case(other), model_type="qwen3_5_moe")]
    cases = [valid, case(other), legacy, dict(legacy, model_type="qwen3_next"), *bad]
    results = json.loads(subprocess.check_output(
        [exe], input=json.dumps(dict(types=types, cases=cases)).encode(), cwd=exe.parent))
    require(len(results) == len(cases) and all("rejected" in r for r in results[4:]),
            "An invalid route was accepted")
    for result, names in zip(results[:2], (expected, other)):
        require(result.get("active") and sorted(result["global"]) == sorted(names),
                "Native route mismatch: " + result.get("rejected", "wrong module set"))
    require(not results[2]["active"] and results[2] == results[3]
            and PREFIX + "0.linear_attn.in_proj_qkv" in results[2]["global"]
            and not any(module.endswith("in_proj_z") for module in results[2]["global"]),
            "Inactive manifest changed the legacy constructor policy")

    routed = set(results[0]["global"])
    keys = set()
    for row in plan["plan"]:
        source = row["source"]
        w4 = source.removesuffix(".weight") in routed
        require(row["route"] == ("W4_G128" if w4 else "BF16"), "Route differs: " + source)
        targets = ([source.replace(".in_proj_qkv.", f".in_proj_{p}.") for p in "qkv"]
                   if source.endswith(".in_proj_qkv.weight") else [source])
        if w4:
            targets = [name.removesuffix(".weight") + "." + field for name in targets
                       for field in ("qweight", "qzeros", "scales")]
        require(targets == row["target_keys"] and not keys.intersection(targets), "Key mismatch: " + source)
        keys.update(targets)
    counts = {i: sum(key.startswith(f"{PREFIX}{i}.") for key in keys) for i in (0, 1, 3)}
    require(len(plan["plan"]) == 851 and len(keys) == 1827 and counts == {0: 16, 1: 32, 3: 19},
            "Incomplete route coverage")
    return dict(layers=len(types), w4_slots=len(routed), dense_slots=len(plan["plan"]) - len(routed),
                predicted_target_keys=len(keys), predicted_layer_keys=counts, invalid_cases_rejected=len(bad),
                alternate_manifest=True, legacy_policy=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--meta", type=Path, default=META)
    parser.add_argument("--config", type=Path, help="Check a converted AWQ config instead of the generated fixture")
    parser.add_argument("--compile-units", action="store_true")
    parser.add_argument("--core", type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="qwen35-mixed-") as temp:
        exe, build = compile_test(Path(temp), args)
        report = dict(scope="Native routing only; key expansion checked in Python", upstream=PIN,
                      patch_sha256=sha256(PATCH.read_bytes()).hexdigest(), **build, **check(exe, args),
                      model_loaded=False, w4_forward=False, edge_verified=False)
    print(json.dumps(report, indent=2))
