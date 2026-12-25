"""Offline C500 development check, not an InfiniLM or native W4 benchmark.

python -B agent_mvp/c500_mixed_text.py SOURCE MIXED_TEXT NEW_OUTPUT [--prompt TEXT]
SOURCE is the pinned CT folder; only its mapped CPU weights are used for checks.
MIXED_TEXT is the complete 67-file export from mixed_awq.py (no norm offsets).
"""
import argparse
from contextlib import ExitStack
from hashlib import sha256
import json
import os
from pathlib import Path
import time

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"

import torch
from torch import nn

import mixed_awq as mix

REV = "687c9f992120467f0b0a1b026697b3588921eee0"
PAYLOAD = 20_081_978_368
CONTROL = "What is 19 + 23? Answer with only the integer."
CONTROL_SHA = "b97eee43617ee64f6cf94caadcf4d50e5a0fe3ac7b22970698dcfb63cc32b93a"


class AWQLinear(nn.Module):
    """Keep only packed [K,N/8] and G128 parameters between calls."""
    def __init__(self, w, z, s):
        super().__init__()
        self.register_buffer("qweight", w)
        self.register_buffer("qzeros", z)
        self.register_buffer("scales", s)

    def dense_kn(self):
        from c500_awq import fused
        return fused(self.qweight, self.qzeros, self.scales, 1024)

    def forward(self, x):
        return x @ self.dense_kn()


def _groups(rows):
    groups = {}
    for row in rows:
        key = row["source"]
        label = key.split(".")[3] if key.startswith(mix.LAYERS) else key
        groups.setdefault(label, []).append(row)
    return {f"model-{i:05d}.safetensors": group for i, group in enumerate(groups.values(), 1)}


def _layout(model, rows):
    params = dict(model.named_parameters())
    size = sum(t.numel() for t in params.values())
    if (len(model.model.layers), len(rows), len(params), size) != (64, 851, 851, 26895998464):
        raise ValueError("Unexpected text model")
    for row in rows:
        key = row["source"].replace("model.language_model.", "model.", 1)
        if key not in params or list(params.pop(key).shape) != row["shape"]:
            raise ValueError(f"Missing or invalid model slot: {key}")
        if row["route"] == "W4_G128":
            linear = model.get_submodule(key.removesuffix(".weight"))
            if not isinstance(linear, nn.Linear) or linear.bias is not None:
                raise ValueError(f"Not a bias-free linear projection: {key}")
    return size


def _prepare(source, folder, plan, audit):
    meta = json.loads((folder / "conversion.json").read_bytes())
    if (mix.MS_REV != REV or meta["revision"] != REV or meta["probe"] is not False
            or (meta["keys"], meta["raw_awq_matched"], meta["payload_bytes"]) != (1827, 1320, PAYLOAD)):
        raise ValueError("Expected the full pinned mixed export")
    cfg, rows = mix.prepare(source, plan)
    refs = mix.reference(audit)
    groups = _groups(rows)
    index = json.loads((folder / mix.INDEX).read_bytes())
    weights = {k: n for n, group in groups.items() for row in group for k in row["target_keys"]}
    if (len(groups) != 67 or len(weights) != 1827 or index["weight_map"] != weights
            or index["metadata"]["total_size"] != PAYLOAD
            or {p.name for p in folder.glob("*.safetensors")} != groups.keys()
            or json.loads((folder / "config.json").read_bytes()) != cfg):
        raise ValueError("Wrong config, index, shard list or tensor assignment")
    for name in mix.MS_FILES:
        if name not in ("config.json", mix.INDEX):
            mix.checked((source if name.endswith(".safetensors") else folder) / name)
    return cfg, rows, groups, refs


def _packed(row, tensors):
    """Q, K, V end on 8-channel boundaries, so concatenate packed columns directly."""
    keys = row["target_keys"]
    if len(keys) not in (3, 9):
        raise ValueError(row["source"])
    parts = [[tensors[k] for k in keys[i::3]] for i in range(3)]
    w, z, s = (xs[0] if len(xs) == 1 else torch.cat(xs, dim=1) for xs in parts)
    n, k = row["shape"]
    if (w.shape != (k, n // 8) or z.shape != (k // 128, n // 8) or s.shape != (k // 128, n)
            or (w.dtype, z.dtype, s.dtype) != (torch.int32, torch.int32, torch.bfloat16)
            or not all(t.is_contiguous() for t in (w, z, s))):
        raise ValueError(f"Invalid packed projection: {row['source']}")
    return w, z, s


def _dense(row, tensors, original):
    # Transformers applies the RMSNorm offset itself; compare and load raw BF16.
    for key, expected in mix.project(row, original.get_tensor).items():
        t = tensors[key]
        if (t.dtype != torch.bfloat16 or t.shape != expected.shape
                or not torch.equal(t.contiguous().view(torch.uint8), expected.contiguous().view(torch.uint8))):
            raise ValueError(f"BF16 mismatch: {key}")
    names = row["target_keys"]
    return tensors[names[0]] if len(names) == 1 else torch.cat([tensors[k] for k in names], dim=0)


def _check_decoded(dense, parts):
    for part in parts:
        a, b = part["range"]
        value = dense[:, a:b].contiguous().cpu()
        if (value.dtype != torch.bfloat16 or list(value.shape) != part["shape"]
                or sha256(value.view(torch.uint8).numpy()).hexdigest() != part["dense_bf16_sha256"]):
            raise ValueError(f"Decoded BF16 mismatch: {part['name']}")


def _install(model, rows, disk, originals, refs, controls, tested):
    keys = {k for row in rows for k in row["target_keys"]}
    if set(disk.keys()) != keys or disk.metadata() != {"format": "pt"}:
        raise ValueError(f"Unexpected shard contents near {rows[0]['source']}")
    tensors = {k: disk.get_tensor(k) for k in keys}
    matched = mix.check_awq(tensors, refs)
    for row in rows:
        key = row["source"]
        name, attr = key.replace("model.language_model.", "model.", 1).rsplit(".", 1)
        if row["route"] == "BF16":
            value = _dense(row, tensors, originals[row["shard"]])
            setattr(model.get_submodule(name), attr, nn.Parameter(value.cuda(), requires_grad=False))
        else:
            layer = AWQLinear(*(t.cuda() for t in _packed(row, tensors)))
            shape = tuple(row["shape"])
            if shape not in tested:
                _check_decoded(layer.dense_kn(), controls[key.removesuffix(".weight")])
                tested[shape] = key
            model.set_submodule(name, layer)
    return matched, len(keys) - matched, sum(t.numel() * t.element_size() for t in tensors.values())


@torch.inference_mode()
def load(source, folder, *, plan=mix.PLAN, audit=mix.AUDIT):
    """Load a single meta skeleton and return the same (model, tokenizer, info) API as c500_text."""
    import transformers
    # Some Transformers 5.8 builds expose this config only from the model package.
    if not hasattr(transformers, "Qwen3_5TextConfig"):
        from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
        transformers.Qwen3_5TextConfig = Qwen3_5TextConfig
    import c500_awq
    import c500_text

    if not torch.cuda.is_available() or "C500" not in torch.cuda.get_device_name().upper():
        raise RuntimeError("This development runner requires a MetaX C500")
    source, folder, plan, audit = map(Path, (source, folder, plan, audit))
    start = time.monotonic()
    print("MIXED_VERIFY", REV, flush=True)
    cfg, rows, groups, refs = _prepare(source, folder, plan, audit)
    controls = {row["prefix"]: row["parts"] for row in json.loads(audit.read_bytes())["success"]}
    model = c500_text._model(cfg["text_config"])
    size = _layout(model, rows)
    ready = time.monotonic()
    awq = bf16 = payload = 0
    tested = {}
    with ExitStack() as stack:
        originals = {name: stack.enter_context(mix.safe_open(str(source / name), framework="pt", device="cpu"))
                     for name in {row["shard"] for row in rows}}
        for i, (name, group) in enumerate(groups.items(), 1):
            with mix.safe_open(str(folder / name), framework="pt", device="cpu") as disk:
                a, b, n = _install(model, group, disk, originals, refs, controls, tested)
            awq += a
            bf16 += b
            payload += n
            if i <= 3 or i % 8 == 0 or i == len(groups):
                print(f"MIXED_LOAD {i}/{len(groups)} AWQ={awq} BF16={bf16}", flush=True)
    missing = [k for k, t in (*model.named_parameters(), *model.named_buffers()) if not t.is_cuda]
    count = sum(isinstance(m, AWQLinear) for m in model.modules())
    if missing or (count, awq, bf16, payload) != (346, 1320, 507, PAYLOAD):
        raise ValueError(f"Incomplete model: {missing[:4]} {(count, awq, bf16, payload)}")
    tok = transformers.AutoTokenizer.from_pretrained(str(folder), local_files_only=True, trust_remote_code=False)
    torch.cuda.synchronize()
    files = [Path(__file__), Path(c500_text.__file__), Path(c500_awq.__file__), Path(mix.__file__),
             plan, audit, folder / "config.json", folder / mix.INDEX, folder / "conversion.json"]
    info = dict(scope="Transformers on C500, raw AWQ -> temporary BF16 -> GEMM",
                native_w4=False, edge_w4=False, revision=REV, device=torch.cuda.get_device_name(),
                torch=str(torch.__version__), triton=c500_awq.triton.__version__, transformers=transformers.__version__,
                parameters=size, layers=len(model.model.layers), slots=len(rows), quantized=count, shards=len(groups),
                awq_hash_matches=awq, bf16_raw_matches=bf16, payload_bytes=payload,
                decoded_shape_controls=list(tested.values()), allocated_bytes=torch.cuda.memory_allocated(),
                verify_s=ready - start, load_s=time.monotonic() - ready,
                sha256={p.name: mix.digest(p) for p in files},
                source_sha256={n: h for n, (_, h) in mix.MS_FILES.items() if n.endswith(".safetensors")})
    print("MIXED_READY", count, "AWQ linears,", len(tested), "distinct decoded shapes", flush=True)
    return model.eval(), tok, info


def generate(model, tok, prompt, limit=48):
    from c500_text import generate as greedy
    if not isinstance(prompt, str) or not prompt.strip() or not 1 <= limit <= 256:
        raise ValueError("Expected a nonempty prompt and 1 to 256 new tokens")
    return greedy(model, tok, prompt, limit)


def run(source, folder, output, *, prompt=None, limit=48, plan=mix.PLAN, audit=mix.AUDIT):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    model, tok, info = load(source, folder, plan=plan, audit=audit)
    mix.write_json(output / "load.json", info)
    results = []
    with (output / "generation.jsonl").open("x", encoding="utf-8") as log:
        for text in [CONTROL] + ([prompt] if prompt is not None else []):
            record = generate(model, tok, text, limit if results else 8)
            if not results:
                # Same CT revision and prompt as c500_evidence_e55co7io.zip, run01.
                record["matches_ct_control"] = (
                    info["revision"] == REV and record["prompt_sha256"] == CONTROL_SHA
                    and record["input_tokens"] == 28 and record["output_token_ids"] == [19, 17, 248046]
                    and record["response"] == "42" and record["stopped"])
            print(json.dumps(record, ensure_ascii=False, allow_nan=False), file=log, flush=True)
            print("MIXED_REPLY", record, flush=True)
            if not record.get("matches_ct_control", True):
                raise ValueError("CT generation control differs; review generation.jsonl")
            results.append(record)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("source", "folder", "output"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--prompt")
    parser.add_argument("--limit", type=int, default=48)
    parser.add_argument("--plan", type=Path, default=mix.PLAN)
    parser.add_argument("--audit", type=Path, default=mix.AUDIT)
    torch.set_num_threads(2)
    run(**vars(parser.parse_args()))
