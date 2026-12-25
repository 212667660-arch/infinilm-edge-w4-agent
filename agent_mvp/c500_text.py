"""Single-process text-only inference with the two pinned Qwen3.8 CT checkpoints."""
import hashlib
import json
import time
from pathlib import Path

import torch
import transformers
from safetensors import safe_open
from torch import nn
from transformers import AutoTokenizer, Qwen3_5ForCausalLM, Qwen3_5TextConfig
from transformers.models.qwen3_5 import modeling_qwen3_5 as q35

import fetch_qwen38 as files


class W4Linear(nn.Module):
    def __init__(self, w, z, s):
        super().__init__()
        self.register_buffer("packed", w)
        self.register_buffer("zero", z)
        self.register_buffer("scale", s)

    def forward(self, x):
        if x.device.type == "cpu":
            from qwen_w4 import cpu_linear
            return cpu_linear(x, self.packed, self.zero, self.scale)
        import c500_ct
        return nn.functional.linear(x, c500_ct.decode(self.packed, self.zero, self.scale))


def _model(config, device="cuda"):
    cfg = Qwen3_5TextConfig.from_dict(config)
    cfg._attn_implementation = "sdpa"
    if device == "cpu":
        import inspect
        for name in ("causal_conv1d_fn", "causal_conv1d_update", "torch_chunk_gated_delta_rule",
                     "torch_recurrent_gated_delta_rule"):
            fn = inspect.unwrap(getattr(q35, name))
            if fn.__module__ != q35.__name__:
                raise RuntimeError(f"Expected torch kernel: {name}")
            setattr(q35, name, fn)
    with torch.device("meta"):
        model = Qwen3_5ForCausalLM(cfg)
    model.model.rotary_emb = q35.Qwen3_5TextRotaryEmbedding(cfg, device=device)
    if hasattr(q35, "torch_causal_conv1d_update"):
        for layer in model.model.layers:
            if hasattr(layer, "linear_attn"):
                # Older Transformers selects the CUDA extension per layer.
                layer.linear_attn.causal_conv1d_fn = None
                layer.linear_attn.causal_conv1d_update = q35.torch_causal_conv1d_update
    return model.eval()


def _plan(model, keys, count):
    """Match every text parameter once, accounting for the four CT fields."""
    remaining = {k for k in keys if not k.startswith(("model.visual.", "mtp."))}
    plan = []
    for key, param in model.named_parameters():
        name, attr = key.rsplit(".", 1)
        source = key.replace("model.", "model.language_model.", 1)
        if source in remaining:
            remaining.remove(source)
            plan.append((name, attr, source, tuple(param.shape)))
        else:
            module = model.get_submodule(name)
            if attr != "weight" or not isinstance(module, nn.Linear) or module.bias is not None:
                raise ValueError(f"missing dense weight: {source}")
            for tail in ("_shape", "_packed", "_zero_point", "_scale"):
                remaining.remove(source + tail)
            plan.append((name, None, source, tuple(param.shape)))
    if remaining or sum(attr is None for _, attr, _, _ in plan) != count:
        raise ValueError(f"unexpected checkpoint: {len(remaining)} extra keys or incorrect CT count")
    return plan


def inspect_layout(folder, device="cuda"):
    folder = Path(folder)
    cfg = json.loads((folder / "config.json").read_text())
    quant = cfg["quantization_config"]["config_groups"]["group_0"]
    weights = quant["weights"]
    if (quant["format"] != "pack-quantized" or weights["num_bits"] != 4
            or weights["group_size"] != 128 or weights["symmetric"] is not False):
        raise ValueError("requires asymmetric compressed-tensors W4 G128")
    model = _model(cfg["text_config"], device)
    index = folder / "model.safetensors.index.json"
    if index.exists():
        keys = json.loads(index.read_text())["weight_map"]
        count = 346
    else:
        with safe_open(str(folder / "model.safetensors"), framework="pt") as shard:
            keys = shard.keys()
        count = 400
    plan = _plan(model, keys, count)
    info = dict(parameters=sum(t.numel() for t in model.parameters()),
                layers=len(model.model.layers), quantized=count, dense=len(plan) - count)
    if info["parameters"] != 26895998464 or info["layers"] != 64 or len(plan) != 851:
        raise ValueError(f"unexpected Qwen text layout: {info}")
    print("TEXT_LAYOUT", info, flush=True)
    return model, plan, info


@torch.inference_mode()
def load(folder, device="cuda"):
    if device not in ("cuda", "cpu"):
        raise ValueError("Expected CPU or CUDA")
    folder = Path(folder)
    ms = (folder / "model.safetensors.index.json").exists()
    manifest = files.MS_FILES if ms else {**files.SMALL, "model.safetensors": (files.SIZE, files.SHA)}
    started = time.monotonic()
    for name, (size, expected) in manifest.items():
        p = folder / name
        if p.stat().st_size != size:
            raise ValueError(f"incomplete: {name}")
        actual = (files.digest(p) if len(expected) == 64 else
                  hashlib.sha1(f"blob {size}\0".encode() + p.read_bytes()).hexdigest())
        if actual != expected:
            raise ValueError(f"hash mismatch: {name}")
    model, plan, info = inspect_layout(folder, device)
    info.update(revision=files.MS_REV if ms else files.REV, device="cpu" if device == "cpu" else torch.cuda.get_device_name(),
                torch=str(torch.__version__), transformers=transformers.__version__,
                sha256={n: h for n, (_, h) in manifest.items() if n.endswith(".safetensors")})
    started_load = time.monotonic()
    info["verify_s"] = started_load - started
    for file in info["sha256"]:
        with safe_open(str(folder / file), framework="pt", device="cpu") as shard:
            keys = set(shard.keys())
            for name, attr, source, shape in plan:
                if (source if attr else source + "_packed") not in keys:
                    continue
                if attr:
                    t = shard.get_tensor(source)
                    if t.shape != shape or t.dtype != torch.bfloat16:
                        raise ValueError(f"invalid dense parameter: {source}")
                    setattr(model.get_submodule(name), attr, nn.Parameter(t.to(device), requires_grad=False))
                else:
                    if tuple(shard.get_tensor(source + "_shape").tolist()) != shape:
                        raise ValueError(f"invalid CT dimensions: {source}")
                    w, z, s = (shard.get_tensor(source + k).to(device) for k in ("_packed", "_zero_point", "_scale"))
                    if w.shape != (shape[0], shape[1] // 8):
                        raise ValueError(f"invalid packed shape: {source}")
                    model.set_submodule(name, W4Linear(w, z, s))
    missing = [n for n, t in (*model.named_parameters(), *model.named_buffers()) if t.device.type != device]
    if missing or sum(isinstance(m, W4Linear) for m in model.modules()) != info["quantized"]:
        raise ValueError(f"incomplete model: {missing[:4]}")
    tok = AutoTokenizer.from_pretrained(str(folder), local_files_only=True, trust_remote_code=False)
    if device == "cuda":
        torch.cuda.synchronize()
        info["allocated_bytes"] = torch.cuda.memory_allocated()
    info["load_s"] = time.monotonic() - started_load
    print("TEXT_LOADED", info, flush=True)
    return model.eval(), tok, info


@torch.inference_mode()
def smoke(folder):
    """Exercise real-width linear/full attention and KV cache before the weights arrive."""
    folder = Path(folder)
    _, _, layout = inspect_layout(folder)
    tok = AutoTokenizer.from_pretrained(str(folder), local_files_only=True, trust_remote_code=False)
    config = json.loads((folder / "config.json").read_text())["text_config"]
    config.update(num_hidden_layers=2, layer_types=["linear_attention", "full_attention"],
                  vocab_size=256, bos_token_id=1, eos_token_id=2, pad_token_id=0)
    model = _model(config)
    model.to_empty(device="cuda").bfloat16()
    model.model.rotary_emb = q35.Qwen3_5TextRotaryEmbedding(model.config, device="cuda")
    test_ids = torch.tensor([[1, 7, 8, 9, 10]], device="cuda")

    def infer_pair():
        prefill = model(input_ids=test_ids, use_cache=True, logits_to_keep=1)
        step = model(input_ids=test_ids[:, -1:], past_key_values=prefill.past_key_values,
                     use_cache=True, logits_to_keep=1)
        return torch.cat([prefill.logits, step.logits], dim=1).float()

    with torch.random.fork_rng(devices=[0]):
        torch.manual_seed(173)
        for name, t in model.named_parameters():
            if t.ndim > 1:
                t.normal_(0, 0.012)
            elif name.endswith("linear_attn.norm.weight"):
                t.fill_(1)
            else:
                t.zero_()
        projections = {}
        for name, module in model.named_modules():
            if not isinstance(module, nn.Linear) or module.out_features <= 256:
                continue
            # Known repeating nibbles 0..7, zero point 3; independent dense BF16 control.
            n, k = module.weight.shape
            w = torch.full((n, k // 8), 0x76543210, dtype=torch.int32, device="cuda")
            z = torch.full((n // 8, k // 128), 0x33333333, dtype=torch.int32, device="cuda")
            s = torch.empty((n, k // 128), dtype=torch.bfloat16, device="cuda").uniform_(0.001, 0.004)
            q = torch.arange(8, device="cuda", dtype=torch.float32).sub_(3)
            module.weight.view(n, -1, 16, 8).copy_(s.float()[:, :, None, None] * q)
            projections[name] = W4Linear(w, z, s)
        reference = infer_pair()
        for name, proj in projections.items():
            model.set_submodule(name, proj)
        actual = infer_pair()
        if not torch.isfinite(reference).all() or reference.std() == 0 or len(projections) != 13:
            raise ValueError("invalid synthetic control")
        torch.testing.assert_close(actual, reference, rtol=0, atol=0)
    result = dict(scope="two synthetic layers, real dimensions, no checkpoint inference",
                  layout=layout, device=torch.cuda.get_device_name(), tokenizer=type(tok).__name__,
                  packed_linears=len(projections), prefill_tokens=test_ids.numel(), decode_tokens=1,
                  exact=True, logits_sha256=hashlib.sha256(actual.cpu().numpy()).hexdigest())
    print("TEXT_SMOKE", result, flush=True)
    return result


def _new_cache(model):
    if hasattr(q35, "torch_causal_conv1d_update") or not hasattr(q35, "DynamicCache"):
        return None
    from transformers.cache_utils import DynamicLayer

    class C500Cache(q35.DynamicCache):
        def update(self, key_states, value_states, layer_idx, *args, **kwargs):
            layer = self.layers[layer_idx]
            if type(layer) is DynamicLayer and not layer.is_initialized:
                # MACA cat rejects the default 1-D empty tensor for noncontiguous KV.
                layer.lazy_initialization(key_states, value_states)
                layer.keys = key_states[..., :0, :]
                layer.values = value_states[..., :0, :]
            return super().update(key_states, value_states, layer_idx, *args, **kwargs)

    return C500Cache(config=model.config)


@torch.inference_mode()
def generate(model, tok, prompt, limit=48):
    text = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                   add_generation_prompt=True, enable_thinking=False)
    ids = tok(text, return_tensors="pt", add_special_tokens=False).input_ids.cuda()
    tokens = []
    past = _new_cache(model)
    torch.cuda.synchronize()
    start = time.monotonic()
    inputs = ids
    for i in range(limit):
        out = model(input_ids=inputs, past_key_values=past, logits_to_keep=1, use_cache=True)
        scores = out.logits[:, -1, :]
        if not torch.isfinite(scores).all():
            raise ValueError("non-finite logits")
        inputs = scores.argmax(dim=-1, keepdim=True)
        token = inputs.item()
        if i == 0:
            first = time.monotonic()
        past = out.past_key_values
        tokens.append(token)
        if token in (248044, 248046):
            break
    end = time.monotonic()
    answer = tok.decode(tokens, skip_special_tokens=True).strip()
    return dict(prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(), input_tokens=ids.numel(),
                output_token_ids=tokens, response=answer, first_token_s=first - start,
                decode_s=end - first, stopped=tokens[-1] in (248044, 248046))


def run(folder, awq_file, context, output):
    import c500_tune

    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    model, tok, info = load(folder)
    info.update(runtime_sha256=files.digest(Path(__file__)),
                decoder_sha256=files.digest(Path(__file__).with_name("c500_ct.py")))
    (output / "load.json").write_text(json.dumps(info, indent=2))

    def reply(prompt):
        record = generate(model, tok, prompt)
        with (output / "generation.jsonl").open("a", encoding="utf-8") as f:
            print(json.dumps(record, ensure_ascii=False, allow_nan=False), file=f)
        print("QWEN_REPLY", record["input_tokens"], record["response"][:150], flush=True)
        return record["response"]

    check = reply("What is 19 + 23? Answer with only the integer.")
    if check != "42":
        raise ValueError("check the saved generation before tuning")
    return c500_tune.run(context, awq_file, reply, output / "tuning")
