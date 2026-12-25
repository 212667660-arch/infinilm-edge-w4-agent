"""Verify representative Qwen3.8 raw-AWQ projections on CPU."""

import hashlib
import json
from pathlib import Path

import torch
from safetensors.torch import load_file

from awq_layout import decode_raw_awq, verify
from raw_awq import load_raw_awq_projection


ROOT = Path(__file__).resolve().parent / "artifacts"
SAMPLES = (
    ("qwen38_k_proj", "source.safetensors", "infinilm_awq.safetensors",
     "model.language_model.layers.3.self_attn.k_proj"),
    ("qwen38_linear_attn", "in_proj_qkv_source.safetensors", "in_proj_qkv_awq.safetensors",
     "model.language_model.layers.0.linear_attn.in_proj_qkv"),
    ("qwen38_linear_attn", "in_proj_z_source.safetensors", "in_proj_z_awq.safetensors",
     "model.language_model.layers.0.linear_attn.in_proj_z"),
)


def sha256(tensor):
    return hashlib.sha256(tensor.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def run():
    projections = []
    for folder, source_name, awq_name, prefix in SAMPLES:
        source = load_file(str(ROOT / folder / source_name))
        awq = load_file(str(ROOT / folder / awq_name))
        counts = verify(source, prefix, awq)
        for name in sorted({key.rsplit(".", 1)[0] for key in awq if key.endswith(".qweight")}):
            loaded_name, _, reference = load_raw_awq_projection(ROOT / folder / awq_name, name)
            dense = decode_raw_awq(awq[name + ".qweight"], awq[name + ".qzeros"],
                                   awq[name + ".scales"], dtype=torch.bfloat16)
            if loaded_name != name or not torch.equal(dense, reference.bfloat16()):
                raise ValueError(f"CPU decoder mismatch: {name}")
            projections.append(dict(
                artifact=awq_name,
                prefix=name,
                shape=list(dense.shape),
                finite=bool(torch.isfinite(dense).all()),
                sha256=sha256(dense),
            ))
        if counts["weights_matched"] <= 0:
            raise ValueError(f"empty layout check: {awq_name}")
    result = dict(
        scope="CPU raw InfiniLM AWQ layout contract",
        group_size=128,
        exact_layout_checks=True,
        projections=projections,
    )
    path = ROOT / "generic_awq_layout_result.json"
    path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return result


if __name__ == "__main__":
    torch.set_num_threads(1)
    run()
