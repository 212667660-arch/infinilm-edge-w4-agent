"""Offline Windows/MSVC test. Run `python -B agent_mvp/infinilm_patch/native_verify.py`.

Requires the same samples and checkout as verify.py, plus the pinned InfiniCore
submodules. Pass --core <InfiniCore> if stored outside the default checkout.
All generated headers, objects, patched sources and tensor dumps are temporary.
"""
from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from verify import DELTA, HERE, LINEAR, LOADER, PATCH, PIN, PREFIX, REPO, convert, git, load_file, torch

MODULES = ("InfiniRT", "InfiniOps", "InfiniCCL")
SOURCES = ("layers/quantization/awq.cpp", "runtime/tensor/view.cc", "runtime/memory.cc",
           "runtime/dtype.cc", "runtime/tensor/tensor.cc", "weights/weights.cpp")
OPS = """fill add silu mul copy causal_conv1d chunk_gated_delta_rule
fused_gated_delta_net_gating recurrent_gated_delta_rule w4_marlin_gemm
w4_marlin_parameters w4_marlin_repack""".split()


def pinned_core(selected):
    default = REPO / "third_party/InfiniCore"
    core_pin = git(REPO, "rev-parse", "HEAD:third_party/InfiniCore").decode().strip()
    if git(default, "rev-parse", "HEAD").decode().strip() != core_pin:
        raise ValueError("InfiniCore revision mismatch")
    pins = {name: git(default, "rev-parse", "HEAD:submodules/" + name).decode().strip()
            for name in MODULES}
    options = [selected] if selected else [
        default, *Path(tempfile.gettempdir()).glob("infinicore-pinned-readonly-*")]
    for root in options:
        subs = root.resolve() / "submodules"
        if all((subs / name / ".git").exists() and
               git(subs / name, "rev-parse", "HEAD").decode().strip() == pin and
               not git(subs / name, "status", "--porcelain", "--untracked-files=no")
               for name, pin in pins.items()):
            return subs, {"InfiniCore": core_pin, **pins}
    raise RuntimeError("Pass --core <InfiniCore> with matching InfiniRT, InfiniOps and InfiniCCL")


def headers(work, core):
    rt, ops, ccl = (core / name for name in MODULES)
    inc = work / "include"
    subprocess.run([sys.executable, "-B", "-X", "utf8", rt / "scripts/generate_public_headers.py",
                    "--output-dir", inc, "--source-output", work / "runtime_dispatch.cc",
                    "--devices", "cpu"], cwd=rt, check=True)
    shutil.copytree(ccl / "include", inc / "infiniccl")
    includes = "".join(f'#include "{p.name}"\n' for p in sorted((ccl / "include").glob("*.h")))
    (inc / "infiniccl/infiniccl.h").write_text("#pragma once\n" + includes, encoding="utf-8")
    prev = Path.cwd()
    try:
        os.chdir(ops)
        sys.path.insert(0, str(ops / "scripts"))
        import generate_public_operator_header as pub
        import generate_wrappers as wrappers
        decls = []
        for name in OPS:
            op = wrappers._parse_operator_header(name)
            entries, _ = wrappers._generate_operator_call_instantiation_entries(op)
            decls.extend(entries)
        hdr = wrappers._generate_operator_call_instantiation_header(OPS, decls)
        (inc / "infini/operator_call_instantiations.h").write_text(hdr, encoding="utf-8")
        pub.generate_public_operator_header(ops / "src/operator.h", inc / "operator.h")
    finally:
        sys.path.pop(0)
        os.chdir(prev)
    return [rt / "include", inc, ops / "src", ops / "include"]


def isolate_cpu(work):
    # Select verbatim functions from the pinned files to avoid linking the
    # unused runtime allocator, graph capture, DMA and Fill dispatch code.
    def section(src, start, end):
        i = src.index(start)
        return src[i:src.index(end, i)]

    tensor, weight = [git(REPO, "show", f"{PIN}:csrc/{s}").decode() for s in SOURCES[-2:]]
    parts = [
        '#include "weights/weights.hpp"\n#include "runtime/dtype.hpp"\n#include <sstream>\n',
        section(tensor, "namespace {", "std::shared_ptr<infinilm::runtime::Memory> allocate"),
        "}\n",
        section(tensor, "namespace infinilm::runtime {", "Tensor Tensor::empty("),
        section(tensor, "Tensor Tensor::from_blob(", "Tensor Tensor::strided_from_blob("),
        section(tensor, "Tensor::operator bool()", "infini::rt::TensorView TensorImpl::view()"),
        section(tensor, "std::string TensorImpl::info()", "Tensor TensorImpl::to_blob_("),
        "}\nnamespace infinilm::weights {\n",
        section(weight, "Weight::Weight(const Tensor &", "Weight::Weight(Runtime &"), "}\n",
    ]
    (work / "host.cpp").write_text("".join(parts), encoding="utf-8")


def build(work, core, vs, sdk):
    for name in (DELTA, LOADER):
        path = work / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(git(REPO, "show", f"{PIN}:{name}"))
    git(work, "apply", str(PATCH))
    isolate_cpu(work)
    kits = Path(os.environ["ProgramFiles(x86)"]) / "Windows Kits/10"
    sdk = sdk or max((kits / "Lib").glob("10.*")).name
    vs = vs or max((Path(os.environ["ProgramFiles(x86)"]) /
                    "Microsoft Visual Studio/2022/BuildTools/VC/Tools/MSVC").glob("14.*"))
    tools = vs / "bin/Hostx64/x64"
    libs = [vs / "lib/x64", kits / "Lib" / sdk / "ucrt/x64", kits / "Lib" / sdk / "um/x64"]
    env = dict(os.environ, LIB=os.pathsep.join(map(str, libs)), PATH=str(tools) + os.pathsep + os.environ["PATH"])
    src = REPO / "csrc"
    inc = [vs / "include", *(kits / "Include" / sdk / sub for sub in ("ucrt", "um", "shared")),
           src, (REPO / DELTA).parent, REPO / "third_party/json/single_include",
           REPO / "third_party/spdlog/include", *headers(work, core)]
    units = [src / s for s in SOURCES] + [work / DELTA, HERE / "native_awq.cpp", work / "host.cpp"]
    subprocess.run([tools / "cl.exe", "/nologo", "/EHsc", "/std:c++17", "/utf-8", "/O2", "/bigobj",
                    "/c", "/MP3", *("/I" + str(path) for path in inc), *units], cwd=work, env=env, check=True)
    objects = [p.stem + ".obj" for p in units]
    sizes = {name: (work / name).stat().st_size for name in objects}
    linked = objects[:4] + objects[-2:]
    subprocess.run([tools / "link.exe", "/nologo", "/OUT:native_awq.exe", *linked],
                   cwd=work, env=env, check=True)
    return dict(msvc=vs.name, windows_sdk=sdk, cpp_standard=17, compiled_object_bytes=sizes,
                linked_objects=linked, patched_delta_compiled=True, patched_delta_linked=False,
                host_subset="Original stride, from_blob, tensor metadata, accessors, info, storage_span_bytes and Weight(Tensor) bodies",
                throwing_stubs=["W4Execution::prepare", "BaseQuantization::forward_allreduce"])


def samples(work):
    hashes = {}
    for name in ("qkv", "z"):
        base = "in_proj_" + name
        src, ref = [LINEAR / (base + suffix + ".safetensors") for suffix in ("_source", "_awq")]
        prior = json.loads(ref.with_suffix(".json").read_text(encoding="utf-8"))
        for path in (src, ref):
            hashes[path.name] = sha256(path.read_bytes()).hexdigest()
            if hashes[path.name] != prior["sha256"][path.name]:
                raise ValueError(f"Sample drift: {path}")
        for key, t in convert(load_file(str(src)), name).items():
            t.contiguous().view(torch.uint8).numpy().tofile(work / (key + ".bin"))
        for key, t in load_file(str(ref)).items():
            if not key.startswith(PREFIX) or list(t.shape) != prior["shapes"][key]:
                raise ValueError(f"Unexpected reference: {key}")
            t.contiguous().view(torch.uint8).numpy().tofile(work / ("ref." + key[len(PREFIX):] + ".bin"))
    return hashes


def run(work, args):
    if git(REPO, "rev-parse", "HEAD").decode().strip() != PIN or git(REPO, "diff", "HEAD", "--", "csrc"):
        raise ValueError(f"Expected clean InfiniLM csrc at {PIN}")
    core, pins = pinned_core(args.core)
    compilation = build(work, core, args.vs, args.sdk)
    hashes = samples(work)
    proc = subprocess.run([work / "native_awq.exe"], check=True, cwd=work, stdout=subprocess.PIPE)
    test = json.loads(proc.stdout)
    return dict(scope="CPU AWQ::get_param_layout for QKV and Z, AWQ::split_params on layer 0 QKV only",
                command="python -B agent_mvp/infinilm_patch/native_verify.py",
                upstream=PIN, pins=pins, patch_sha256=sha256(PATCH.read_bytes()).hexdigest(),
                build=compilation, sample_sha256=hashes, **test, w4_forward=False,
                full_model_loaded=False, edge_verified=False)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--core", type=Path)
    parser.add_argument("--vs", type=Path)
    parser.add_argument("--sdk")
    args = parser.parse_args()
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory(prefix="awq-native-") as tmp:
        result = run(Path(tmp), args)
    report = json.dumps(result, indent=2, allow_nan=False)
    (HERE / "native_result.json").write_text(report + "\n", encoding="utf-8")
    print(report)
