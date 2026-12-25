"""Export the pinned Qwen3.8 text checkpoint for qwen35_mixed.patch, one layer at a time."""
import argparse
from contextlib import ExitStack
from hashlib import sha256
import json
from pathlib import Path
import shutil
import tempfile

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from awq_layout import convert, verify
from fetch_qwen38 import MS_FILES, MS_REV, digest

HERE = Path(__file__).resolve().parent
PLAN = HERE.parent / "_review_build/ms-687c9f99/mixed_slot_plan.json"
PLAN_SHA = "ebaf911d6187432cc2bb38a067dea49efd07cf7a523c191008dce22058a1a313"
AUDIT = HERE / "artifacts/qwen38_ct_awq_full_verify_20261222.json"
AUDIT_SHA = "2e5adb6fd5bdc5ef3d170fc0e7081d4ecbff7fd5dc0d7d44dfe6ac1e5bafb078"
INDEX = "model.safetensors.index.json"
CT = ("_shape", "_packed", "_scale", "_zero_point")
LAYERS = "model.language_model.layers."


def checked(path):
    size, expected = MS_FILES[path.name]
    if path.stat().st_size != size or digest(path) != expected:
        raise ValueError(f"Incomplete or different checkpoint: {path.name}")
    return path


def routes(config, index, rows):
    # Match the exact tensor fields. The source ignore list also names parents of W4 layers.
    remaining = {k: v for k, v in index.items() if not k.startswith(("model.visual.", "mtp."))}
    w4, targets = [], set()
    for row in rows:
        key = row["source"]
        dense = key in remaining
        if row["route"] != ("BF16" if dense else "W4_G128"):
            raise ValueError(f"Wrong precision: {key}")
        for tail in ("",) if dense else CT:
            if remaining.pop(key + tail, None) != row["shard"]:
                raise ValueError(f"Missing or misplaced source: {key + tail}")
        if not dense:
            w4.append(key.removesuffix(".weight"))
        for name in row["target_keys"]:
            if name in targets:
                raise ValueError(f"Duplicate target: {name}")
            targets.add(name)
    if remaining or (len(rows), len(w4), len(targets)) != (851, 346, 1827):
        raise ValueError("Incomplete text checkpoint plan")
    cfg = dict(config, language_model_only=True)
    cfg.pop("vision_config", None)
    cfg["quantization_config"] = dict(quant_method="awq", bits=4, version="GEMM",
                                      zero_point=True, group_size=128, qwen35_w4_modules=sorted(w4))
    return cfg


def prepare(folder, plan=PLAN):
    if digest(plan) != PLAN_SHA:
        raise ValueError("Unexpected mixed slot plan")
    rows = json.loads(plan.read_bytes())["plan"]
    cfg = json.loads(checked(folder / "config.json").read_bytes())
    index = json.loads(checked(folder / INDEX).read_bytes())["weight_map"]
    return routes(cfg, index, rows), rows


def project(row, read, *, check=False):
    key, shape = row["source"], tuple(row["shape"])
    if row["route"] == "BF16":
        value = read(key)
        if value.dtype != torch.bfloat16 or value.shape != shape:
            raise ValueError(f"Invalid BF16 parameter: {key}")
        # Leave norm offsets to InfiniLM's _remap_qwen3_5, exactly once.
        if key.endswith(".linear_attn.in_proj_qkv.weight"):
            result = {key.replace("qkv.weight", p + ".weight"): t
                      for p, t in zip("qkv", value.split((2048, 2048, 6144), dim=0))}
        else:
            result = {key: value}
    else:
        prefix = key.removesuffix(".weight")
        src = {"weight" + tail: read(key + tail) for tail in CT}
        dims = src["weight_shape"]
        if dims.dtype != torch.int64 or dims.shape != (2,) or tuple(dims.tolist()) != shape:
            raise ValueError(f"Invalid CT dimensions: {key}")
        result = convert(src, prefix)
        if check:
            verify(src, prefix, result)
    if set(result) != set(row["target_keys"]):
        raise ValueError(f"Projection output mismatch: {key}")
    return result


def batches(folder, rows, *, check=False):
    groups = {}
    for row in rows:
        key = row["source"]
        label = key.split(".")[3] if key.startswith(LAYERS) else key
        groups.setdefault(label, []).append(row)
    with ExitStack() as stack:
        shards = {name: stack.enter_context(safe_open(str(folder / name), framework="pt", device="cpu"))
                  for name in sorted({r["shard"] for r in rows})}
        for label, group in groups.items():
            batch = {}
            for row in group:
                batch.update(project(row, shards[row["shard"]].get_tensor, check=check))
            yield label, batch
            del batch


def write_shard(path, tensors):
    save_file(tensors, str(path), metadata={"format": "pt"})
    with safe_open(str(path), framework="pt") as disk:
        if disk.metadata() != {"format": "pt"} or set(disk.keys()) != set(tensors):
            raise ValueError(f"Invalid shard: {path.name}")
        for key, value in tensors.items():
            actual = disk.get_tensor(key)
            if value.dtype != actual.dtype or not torch.equal(actual, value):
                raise ValueError(f"Saved tensor differs: {key}")
    return sum(t.numel() * t.element_size() for t in tensors.values())


def reference(path):
    if digest(path) != AUDIT_SHA:
        raise ValueError("Unexpected C500 layout report")
    return {p["name"] + "." + tail: (p["raw_shapes"][tail], checksum)
            for module in json.loads(path.read_bytes())["success"] for p in module["parts"]
            for tail, checksum in p["raw_sha256"].items()}


def check_awq(tensors, refs):
    count = 0
    for key, tensor in tensors.items():
        if key.endswith((".qweight", ".qzeros", ".scales")):
            shape, expected = refs[key]
            dtype = torch.bfloat16 if key.endswith(".scales") else torch.int32
            if (list(tensor.shape) != shape or tensor.dtype != dtype or
                    sha256(tensor.view(torch.uint8).numpy()).hexdigest() != expected):
                raise ValueError(f"C500 reference mismatch: {key}")
            count += 1
    return count


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


@torch.inference_mode()
def export(folder, output, *, probe=False, plan=PLAN, audit=AUDIT):
    cfg, rows = prepare(folder, plan)
    refs = reference(audit)
    if output.exists():
        raise FileExistsError(output)
    if probe:
        rows = [r for r in rows if r["source"].startswith(tuple(f"{LAYERS}{i}." for i in (0, 1, 3)))]
    extras = [] if probe else [n for n in MS_FILES if n not in ("config.json", INDEX)
                               and not n.endswith(".safetensors")]
    for name in sorted({row["shard"] for row in rows} | set(extras)):
        checked(folder / name)
    output.parent.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(output.parent).free < (2 if probe else 22) * 1024**3:
        raise OSError("Not enough space for checked export")
    weights, layer_keys = {}, {}
    total = matched = 0
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".mixed-") as tmp:
        stage = Path(tmp) / "text"
        stage.mkdir()
        for i, (label, tensors) in enumerate(batches(folder, rows), 1):
            name = f"model-{i:05d}.safetensors"
            matched += check_awq(tensors, refs)
            total += write_shard(stage / name, tensors)
            weights.update(dict.fromkeys(tensors, name))
            layer_keys[label] = len(tensors)
            del tensors
            print(f"{label}: {len(weights)} keys, {matched} AWQ hashes matched", flush=True)
        if ((len(weights), matched) != ((67, 36) if probe else (1827, 1320)) or
                [layer_keys[str(i)] for i in (0, 1, 3)] != [16, 32, 19]):
            raise ValueError("Incomplete converted checkpoint")
        report = dict(revision=MS_REV, keys=len(weights), raw_awq_matched=matched,
                      payload_bytes=total, group_keys=layer_keys, probe=probe, engine_loaded=False)
        write_json(stage / "conversion.json", report)
        # Never let a partial probe masquerade as a loadable checkpoint.
        if not probe:
            for name in extras:
                shutil.copyfile(folder / name, stage / name)
            write_json(stage / INDEX, dict(metadata={"total_size": total}, weight_map=weights))
            write_json(stage / "config.json", cfg)
        stage.rename(output)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path, help="New directory, never the source checkpoint")
    parser.add_argument("--probe", action="store_true", help="Only layers 0, 1, 3; no model config")
    parser.add_argument("--plan", type=Path, default=PLAN)
    parser.add_argument("--audit", type=Path, default=AUDIT)
    torch.set_num_threads(2)
    print(json.dumps(export(**vars(parser.parse_args()))))
