"""Build a standalone InfiniLM W4Execution smoke test. No model or device calls."""
import argparse
import json
import os
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from metax_probe import ROOT, build_only, sha


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sdk", type=Path, help="Parent of InfiniLM, InfiniRT, InfiniOps and InfiniCCL")
    parser.add_argument("output", type=Path, help="New build directory")
    parser.add_argument("--include", type=Path, help="Parent of spdlog/ and nlohmann/ if submodules are absent")
    args = parser.parse_args()
    sdk, out = args.sdk.resolve(), args.output.resolve()
    lm, rt = sdk / "InfiniLM", sdk / "InfiniRT"
    maca = Path(os.environ.get("MACA_PATH", "/opt/maca")).resolve()
    env = dict(os.environ, MACA_PATH=str(maca))
    out.mkdir()
    ops, provider = out / "ops", out / "provider"
    for sub in ("scripts", "src", "include"):
        shutil.copytree(sdk / "InfiniOps" / sub, ops / sub, symlinks=True)
    for script in (["generate_public_operator_header.py"],
                   ["generate_wrappers.py", "--devices", "metax", "--ops", "add", "copy", "gemm", "fill", "--strict-ops"]):
        subprocess.run([sys.executable, "-B", "scripts/" + script[0], *script[1:]], cwd=ops, check=True)
    ccl = out / "include/infiniccl"
    shutil.copytree(sdk / "InfiniCCL/include", ccl)
    if not (ccl / "infiniccl.h").exists():
        (ccl / "infiniccl.h").write_text('#pragma once\n#include "comm.h"\n#include "data_type.h"\n#include "return_status.h"\n')
    rel = Path("csrc/layers/quantization")
    (out / rel).mkdir(parents=True)
    sources = [out / rel / name for name in ("w4_execution.cpp", "w4_marlin_adapter.cpp")]
    for path in sources:
        path.write_bytes((lm / rel / path.name).read_text(encoding="utf8").encode())
    patch = ROOT.parent / "metax_awq.patch"
    subprocess.run(["git", "-c", "core.autocrlf=false", "apply", "--whitespace=error", "-"],
                   input=patch.read_bytes(), cwd=out, check=True)
    if [sha(path) for path in sources] != [
        "ba28149fc26862f38ee9259d53cb2b7e22af0ac83ba8eb8f092fd0acfbb7a162",
        "cb66f37867f547cd76c81ead7dbfad60dd4cbe810e1843114758173625a68e5f",
    ]:
        raise ValueError("Expected patched InfiniLM a9bb2557 sources")
    import torch
    abi = int(torch._C._GLIBCXX_USE_CXX11_ABI)
    build_only(provider, sdk, abi)
    extra = ([args.include.resolve()] if args.include else
             [lm / "third_party/json/single_include", lm / "third_party/spdlog/include"])
    includes = [lm / "csrc", lm / rel, *extra, out / "include", rt / "include", provider / "include",
                ops / "include", ops / "generated/include", ops / "src", maca / "include"]
    flags = ["-std=c++17", "-O1", "-fPIC", "-DWITH_METAX=1", "-DINFINILM_METAX_AWQ=1",
             "-DUSE_INFINIRT_GRAPH", f"-D_GLIBCXX_USE_CXX11_ABI={abi}"]
    flags += ["-I" + str(p) for p in includes]
    runtime = lm / "csrc/runtime"
    sources += [ROOT / "w4_smoke.cpp", provider / "runtime_dispatch.cc", rt / "src/reusable_memory_pool.cc",
                ops / "src/tuning.cc", ops / "src/host_range_profiler.cc", ops / "generated/src/cache_clear_dispatch.cc",
                *sorted((ops / "generated/src").glob("operator_call_instantiations_*.cc")),
                lm / "csrc/execution/trace/op_trace.cc", lm / "csrc/execution/graph/graph.cc",
                *[runtime / (f + ".cc") for f in ("context_impl", "device", "dtype", "memory", "runtime",
                                                    "tensor/copy", "tensor/tensor", "tensor/view")]]

    def compile_one(path):
        obj = out / (path.stem + ".o")
        cmd = ["g++", "-ffunction-sections", "-fdata-sections"]
        if path.name.startswith("operator_call_instantiations_"):
            cmd = [maca / "mxgpu_llvm/bin/mxcc", "-x", "maca"]
        if ops in path.parents:
            cmd.extend(["-I" + str(ops / "src"), "-I" + str(ops / "generated")])
        subprocess.run([*cmd, *flags, "-c", path, "-o", obj], cwd=out, env=env, check=True, timeout=240)
        print("BUILT", obj.name, flush=True)
        return obj

    with ThreadPoolExecutor(2) as pool:
        objects = list(pool.map(compile_one, sources))
    exe = out / "w4_smoke"
    subprocess.run(["g++", "-pthread", "-Wl,--gc-sections", "-Wl,-z,defs", *objects,
                    provider / "provider.o", provider / "tensor_view.o", f"-L{maca}/lib", f"-L{maca}/lib64",
                    "-lmcblas", "-lmcruntime", "-lmccompiler", f"-Wl,-rpath,{maca}/lib:{maca}/lib64",
                    "-o", exe], cwd=out, check=True)
    symbols = subprocess.check_output(["nm", "-C", exe], text=True)
    if " T project_awq_words" not in symbols or "W4Execution::forward(" not in symbols or "W4Marlin" in symbols:
        raise RuntimeError("Unexpected projection path")
    message = subprocess.check_output([exe], cwd=out, text=True, timeout=15).strip()
    if not message.startswith("LINK_ONLY:"):
        raise RuntimeError(message)
    report = dict(stage="link_only", device_run=False, patch=sha(patch), provider=sha(provider / "provider.maca"),
                  smoke=sha(ROOT / "w4_smoke.cpp"), executable=sha(exe), abi=abi)
    (out / "result.json").write_text(json.dumps(report, indent=2))
    print(message, report, flush=True)


if __name__ == "__main__":
    main()
