"""Check the InfiniLM patch offline against two real Qwen3.8 layer 0 projections.

Run `python agent_mvp/infinilm_patch/verify.py` alongside the pinned InfiniLM
checkout after `python agent_mvp/awq_layout.py --linear --fetch`. Only the
Torch loader functions run. This check never imports a native engine.
"""

from __future__ import annotations

import ast
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace

import torch
from safetensors.torch import load_file, save_file

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from awq_layout import LINEAR, convert, verify
from qwen_w4 import COMMUNITY

PATCH = HERE / "qwen35_awq.patch"
REPO = HERE.parents[1] / "InfiniLM"
PIN = "a9bb25572831ecc299b6f3c8af178f4e62970c8f"
LOADER = "python/infinilm/modeling_utils.py"
DELTA = "csrc/models/qwen3_next/qwen3_next_gated_deltanet.cpp"
PREFIX = "model.language_model.layers.0.linear_attn.in_proj_"
CONFIG = dict(
    model_type="qwen3_5",
    text_config=dict(hidden_size=5120, linear_key_head_dim=128, linear_num_key_heads=16,
                     linear_value_head_dim=128, linear_num_value_heads=48),
    quantization_config=dict(quant_method="awq", version="GEMM", zero_point=True,
                             bits=4, group_size=128, quantize_in_proj_z=True),
)


def git(root, *args):
    return subprocess.run(["git", *args], cwd=root, check=True, stdout=subprocess.PIPE).stdout


def loader(path):
    # Keep the upstream bodies intact and skip imports requiring a compiled engine.
    source = path.read_text(encoding="utf-8")
    compile(source, str(path), "exec")
    names = {"_require_torch_checkpoint", "load_state_dict", "_declares_tied_embeddings",
             "drop_keys", "_is_qwen_offset_norm", "_offset_qwen_norm_weight", "_remap_qwen3_5"}
    tree = ast.parse(source)
    tree.body = [f for f in tree.body if isinstance(f, ast.FunctionDef) and f.name in names]
    # No native tensor types in this isolated Torch-only check.
    ns = {"infinicore": SimpleNamespace(Tensor=())}
    exec(compile(tree, str(path), "exec"), ns)
    return ns["load_state_dict"], ns["_remap_qwen3_5"]


def compare(actual, expected):
    if actual.keys() != expected.keys():
        raise ValueError(f"Key mismatch: {actual.keys() ^ expected.keys()}")
    for key, t in actual.items():
        if t.dtype != expected[key].dtype or not torch.equal(t, expected[key]):
            raise ValueError(f"Unexpected data: {key}")


def regressions(before, after, fused, expected):
    dense = {PREFIX + "qkv.weight": torch.arange(10240 * 2).reshape(10240, 2)}
    plain = dict(CONFIG, quantization_config=None)
    for tensors, cfg in [(dense, plain), (fused, plain), (expected, CONFIG),
                         (fused, dict(CONFIG, model_type="qwen3_5_moe"))]:
        compare(after(tensors, cfg), before(tensors, cfg))

    quant = CONFIG["quantization_config"]
    aliases = dict(quant_method="awq", version="gemm", zero_point=True, w_bit=4,
                   q_group_size=128, quantize_in_proj_z=True)
    compare(after(fused, dict(CONFIG, quantization_config=aliases)), expected)
    nested = dict(model_type="qwen3_5", text_config=dict(CONFIG["text_config"], quantization_config=quant))
    compare(after(fused, nested), expected)
    default_group = {k: v for k, v in quant.items() if k != "group_size"}
    compare(after(fused, dict(CONFIG, quantization_config=default_group)), expected)

    # A shard may contain only scales or only zero points. Exercise other group
    # sizes with synthetic tables; the real checkpoint above uses G128 only.
    group_rows = {-1: 1, 32: 160, 64: 80}
    for group, rows in group_rows.items():
        cfg = dict(CONFIG, quantization_config=dict(quant, group_size=group))
        for field, pack in (("scales", 1), ("qzeros", 8)):
            key = PREFIX + "qkv." + field
            width = 10240 // pack
            table = torch.arange(rows * width, dtype=torch.int32).reshape(rows, width)
            if field == "scales":
                table = (table % 251 + 1).bfloat16()
            reference = {PREFIX + name + "." + field: table[:, a // pack:b // pack]
                         for name, a, b in (("q", 0, 2048), ("k", 2048, 4096), ("v", 4096, 10240))}
            compare(after({key: table}, cfg), reference)

    rejected = []

    def reject(tag, tensors, cfg, message):
        try:
            after(tensors, cfg)
        except ValueError as exc:
            if not str(exc).startswith(message):
                raise
            rejected.append(tag)
        else:
            raise ValueError(f"Accepted invalid input: {tag}")

    for field in ("qweight", "qzeros", "scales"):
        key = PREFIX + "qkv." + field
        for tag, bad, message in [
            ("bad_width", {key: fused[key][:, :-1]}, "Invalid AWQ"),
            ("bad_rows", {key: fused[key][:-1]}, "Invalid AWQ"),
            ("collision", {key: fused[key], PREFIX + "q." + field: expected[PREFIX + "q." + field]},
             "Fused weight remap collision"),
        ]:
            reject(f"{field}.{tag}", bad, CONFIG, message)

    # Invalid packing must fail on the first field, even if its shape looks valid.
    key = PREFIX + "qkv.qweight"
    shard = {key: fused[key]}
    for field in ("bits", "version", "zero_point"):
        incomplete = {k: v for k, v in quant.items() if k != field}
        reject(f"config.missing_{field}", shard, dict(CONFIG, quantization_config=incomplete),
               "Invalid AWQ W4 GEMM")
    for tag, changed in (
        ("wrong_bits", dict(bits=8)), ("float_bits", dict(bits=4.0)),
        ("conflicting_bits", dict(w_bit=8)), ("gemv", dict(version="GEMV")),
        ("symmetric", dict(zero_point=False)), ("integer_zero_point", dict(zero_point=1)),
        ("checkpoint_format", dict(checkpoint_format="gptq")),
        ("packing_format", dict(packing_format="marlin")),
        ("bad_group", dict(group_size=16)), ("float_group", dict(group_size=128.0)),
        ("conflicting_groups", dict(q_group_size=64)),
    ):
        message = "Invalid AWQ group size" if "group" in tag else "Invalid AWQ W4 GEMM"
        reject(f"config.{tag}", shard, dict(CONFIG, quantization_config=dict(quant, **changed)), message)
    for field in ("qzeros", "scales"):
        key = PREFIX + "qkv." + field
        reject(f"{field}.g128_as_g64", {key: fused[key]},
               dict(CONFIG, quantization_config=dict(quant, group_size=64)), "Invalid AWQ linear")
    return dict(unchanged=["dense", "non_awq", "already_split", "moe"],
                matched_g128=["aliases_lowercase", "nested_text_config", "default_group"],
                synthetic_scale_and_zero_rows=group_rows, rejected=rejected)


def run(work):
    if git(REPO, "rev-parse", "HEAD").decode().strip() != PIN:
        raise RuntimeError(f"Expected InfiniLM {PIN}")
    git(REPO, "apply", "--check", str(PATCH))
    for name in (LOADER, DELTA):
        path = work / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(git(REPO, "show", f"{PIN}:{name}"))
    _, before = loader(work / LOADER)
    git(work, "apply", str(PATCH))
    read, after = loader(work / LOADER)
    raw, fused, expected, hashes = {}, {}, {}, {}
    for name in ("qkv", "z"):
        base = LINEAR / ("in_proj_" + name)
        src = base.with_name(base.name + "_source.safetensors")
        awq = base.with_name(base.name + "_awq.safetensors")
        prior = json.loads(awq.with_suffix(".json").read_text(encoding="utf-8"))
        for path in (src, awq):
            hashes[path.name] = sha256(path.read_bytes()).hexdigest()
            if hashes[path.name] != prior["sha256"][path.name]:
                raise ValueError(f"Sample drift: {path}")
        raw[name] = load_file(str(src))
        # Pack QKV as one tensor first. The reference file was packed per projection.
        for key, tensor in convert(raw[name], "fused").items():
            fused[PREFIX + name + key[len("fused"):]] = tensor
        expected.update(load_file(str(awq)))
    file = str(work / "fused.safetensors")
    save_file(fused, file, metadata={"format": "pt"})
    loaded = read(file)
    compare(loaded, fused)
    original = before(loaded, CONFIG, defer_tie=True)
    actual = after(loaded, CONFIG, defer_tie=True)
    compare(actual, expected)
    totals = dict(weights_matched=0, zeros_matched=0, scales_matched=0)
    for name, data in raw.items():
        subset = {k: v for k, v in actual.items() if (name == "z") == k.startswith(PREFIX + "z.")}
        counts = verify(data, PREFIX + name, subset)
        for k in totals:
            totals[k] += counts[k]
    return dict(
        scope="InfiniLM isolated Python Torch loader and remap, CPU, Qwen3.8-27B layer 0 QKV/Z",
        upstream=PIN, git_apply_check=True, patch_sha256=sha256(PATCH.read_bytes()).hexdigest(),
        source="https://huggingface.co/" + COMMUNITY, sha256=hashes, config=CONFIG,
        torch=torch.__version__, fused_tensors=len(loaded),
        upstream_missing=sorted(expected.keys() - original.keys()),
        upstream_unexpected=sorted(original.keys() - expected.keys()),
        patched_tensors_matched=len(actual), **totals,
        regressions=regressions(before, after, loaded, expected),
        cpp_compiled=False, native_execution=False, full_model_loaded=False,
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory(dir=HERE) as root:
        result = run(Path(root))
    report = json.dumps(result, indent=2, allow_nan=False)
    (HERE / "result.json").write_text(report + "\n", encoding="utf-8")
    print(report)
