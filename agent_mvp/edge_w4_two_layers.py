"""Replay three pinned texts through local tokenization, dense layer 0 and native W4 layer 1."""
import argparse
import json
import zipfile
from hashlib import sha256
from pathlib import Path

import torch
from tokenizers import Tokenizer
from torch.nn.functional import linear, silu

import edge_w4_decoder as d
import edge_w4_text as text
import edge_w4_resident as resident
from fetch_qwen38 import MS_FILES, digest

SAMPLE = d.probe.SAMPLE.parent / 'first_text.safetensors'
OUTPUT = d.ART / (text.ROOT + 'r16_two_layers')
STREAM = d.ART / (text.ROOT + 'r17_stream')


def load_first():
    if digest(SAMPLE) != text.read_json(SAMPLE.with_suffix('.json'))['sha256']:
        raise ValueError('Unexpected layer 0 weights or embeddings')
    state = d.load_file(str(SAMPLE))
    prefix = d.LAYERS + '0.'
    w = {k[len(prefix):].removeprefix('linear_attn.'): v for k, v in state.items() if k.startswith(prefix)}
    return state, w


def first(h, w, cache=None, *, batched=False, block=64):
    if batched and (not isinstance(cache, list) or len(cache) != len(h) or not 1 <= len(h) <= 16
                    or h.shape != (len(h), 5120) or h.dtype != torch.bfloat16 or any(c is None for c in cache)):
        raise ValueError('Batched decode needs one existing cache per BF16 row')
    x = d.rms(h, w['input_layernorm.weight'])
    qkv = linear(x, w['in_proj_qkv.weight'])
    z = linear(x, w['in_proj_z.weight'])
    if batched:
        steps = [d.delta_step(x[i:i+1], qkv[i:i+1], z[i:i+1], w, c, 64, True) for i, c in enumerate(cache)]
        gated, cache = torch.cat([y for y, _ in steps]), [c for _, c in steps]
    else:
        gated, cache = d.delta_step(x, qkv, z, w, cache, d.prefill_chunk(len(h), block), True)
    h = h + linear(gated, w['out_proj.weight'])
    x = d.rms(h, w['post_attention_layernorm.weight'])
    y = silu(linear(x, w['mlp.gate_proj.weight'])) * linear(x, w['mlp.up_proj.weight'])
    return h + linear(y, w['mlp.down_proj.weight']), cache


def check(x, y):
    err = d.error(x, y)
    err['worst_token'] = int(((x.float() - y.float()).norm(dim=-1) /
                              y.float().norm(dim=-1).clamp_min(1e-12)).argmax())
    err['passed'] = max(err['relative_l2'], err['worst_token_relative_l2']) <= d.probe.LIMIT
    return err


@torch.inference_mode()
def run(exe, output, config, evidence, stream):
    proof = resident.audit(resident.OUTPUT, config, evidence)
    exe = exe.resolve(strict=True)
    device, build = d.environment(exe)
    tok = SAMPLE.with_name('tokenizer.json')
    if ('RTX 4060 Laptop' not in device or build != proof['build'] or
            proof != text.read_json(resident.OUTPUT / 'verified.json') or
            proof['decisions']['eight_to_reuse']['reason'] != 'accepted' or
            digest(tok) != MS_FILES[tok.name][1]):
        raise ValueError('Unverified decoder, sample or tokenizer')
    tokenizer = Tokenizer.from_file(str(tok))
    state, w = load_first()
    layer1 = d.parameters()
    output.mkdir(parents=True)
    with zipfile.ZipFile(text.CPU) as z, d.resident(exe) as live:
        for label, data in json.loads(z.read('result.json'))['inputs'].items():
            ids = tokenizer.encode(data['text'], add_special_tokens=False).ids
            if ids != data['ids']:
                raise ValueError('Token mismatch')
            h = torch.stack([state[f'token.{token}'] for token in ids])
            if not stream:
                x, _ = first(h, w)
                (output / f'{label}_0.bf16').write_bytes(d.probe.raw(x))
            for p in text.schedule(len(ids)):
                cache0, cache, outputs, gates, inputs = None, None, [], [], []
                for frame in (h if stream else x).split([p] + [1] * (len(ids) - p)):
                    if stream:
                        frame, cache0 = first(frame, w, cache0)
                    inputs.append(frame)
                    y, cache, g = d.step(live, frame, layer1, config, cache)
                    outputs.append(y)
                    gates.append(g)
                raw = d.probe.raw(torch.cat(outputs))
                intermediate = d.probe.raw(torch.cat(inputs))
                rec = dict(ids=ids, first_sha256=sha256(intermediate).hexdigest(),
                           sha256=sha256(raw).hexdigest(), state=d.signatures([cache]), gated=d.signatures([gates]))
                if stream:
                    rec['state0'] = d.signatures([cache0])
                    (output / f'{label}_{p}_0.bf16').write_bytes(intermediate)
                (output / f'{label}_{p}.bf16').write_bytes(raw)
                d.write_json(output / f'{label}_{p}.json', rec)
            print('verified tokenizer, evaluated two layers:', label, len(ids), flush=True)
    d.write_json(output / 'runtime.json', dict(device=device, build=build, config=config, torch=torch.__version__,
                 sample_sha256=digest(SAMPLE), tokenizer_sha256=digest(tok), cpu_sha256=text.CPU_SHA, stream=stream))


def audit(output, config, stream=False):
    info = text.read_json(output / 'runtime.json')
    if (info['cpu_sha256'] != text.CPU_SHA or info['tokenizer_sha256'] != MS_FILES['tokenizer.json'][1]
            or info['config'] != config or info['build'] != text.read_json(resident.OUTPUT / 'verified.json')['build']
            or info.get('stream', False) is not stream
            or info['sample_sha256'] != text.read_json(SAMPLE.with_suffix('.json'))['sha256']):
        raise ValueError('Two-layer runtime mismatch')
    first_rows, rows = {}, []
    with zipfile.ZipFile(text.CPU) as z:
        for label, data in json.loads(z.read('result.json'))['inputs'].items():
            reference = d.bf16(z.read(label + '_input.bf16'), 5120)
            for p in text.schedule(data['length']):
                name = f'{label}_{p}'
                key = name if stream else label
                x = (output / f'{key}_0.bf16').read_bytes()
                first_rows[key] = check(d.bf16(x, 5120), reference)
                r = text.read_json(output / (name + '.json'))
                y = (output / (name + '.bf16')).read_bytes()
                if (r['ids'] != data['ids'] or r['first_sha256'] != sha256(x).hexdigest()
                        or (stream and len(r['state0']) != 2)
                        or r['sha256'] != sha256(y).hexdigest() or len(r['state']) != 2
                        or len(r['gated']) != data['length'] - p + 1):
                    raise ValueError(f'Invalid saved run: {name}')
                err = check(d.bf16(y, 5120), d.bf16(z.read('cpu_' + label + f'_pre{p}.bf16'), 5120))
                rows.append(dict(label=label, prefix=p, **err))
    scope = ('Both layers incremental vs CPU full layer 0 and incremental layer 1' if stream else
             'Tokenizer, selected embeddings, full BF16 layer 0, incremental W4 layer 1')
    return dict(scope=scope,
                model_revision=d.probe.MS_REV, full_model=False, contest_edge_verified=False, first=first_rows,
                limit=d.probe.LIMIT, passed=sum(r['passed'] for r in rows),
                max_l2=max(r['relative_l2'] for r in rows),
                max_token=max(r['worst_token_relative_l2'] for r in rows),
                accepted=all(r['passed'] for r in [*first_rows.values(), *rows]), runs=rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--exe', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--stream', action='store_true', help='Use independent incremental caches at both layers')
    args = parser.parse_args()
    args.output = args.output or (STREAM if args.stream else OUTPUT)
    config, evidence = text.setup()
    if args.exe:
        run(args.exe, args.output, config, evidence, args.stream)
    result = audit(args.output, config, args.stream)
    saved = args.output / 'result.json'
    if args.exe:
        d.write_json(saved, result)
    elif text.read_json(saved) != result:
        raise ValueError('Two-layer replay changed')
    print(json.dumps({k: v for k, v in result.items() if k not in ('runs', 'first')}, indent=2, allow_nan=False))
    raise SystemExit(0 if result['accepted'] else 1)
