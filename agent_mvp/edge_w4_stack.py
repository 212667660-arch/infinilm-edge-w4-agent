"""Stream Qwen3.8 text layers through the InfiniLM --stack W4 runner on a small GPU."""
import argparse
from contextlib import contextmanager, ExitStack
from hashlib import sha256
import json
import math
from pathlib import Path
import subprocess
from threading import Timer
from time import perf_counter

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

import edge_w4_decoder as d
import edge_w4_two_layers as layers
import mixed_awq as mix
from c500_mixed_text import CONTROL
from edge_w4_batch import signature
from layer_proposal import CONTROL as MULTIPLE

MODEL = d.probe.SAMPLE.parent
PACK = MODEL.parent / 'stack-awq'
OUTPUT = d.ART / 'edge_w4_decoder_local_20261226_r25_stack'
WIDTHS = [(5120, 2048), (5120, 2048), (5120, 6144), (5120, 6144),
          (6144, 5120), (5120, 17408), (5120, 17408), (17408, 5120)]
FIELDS = ('qweight', 'qzeros', 'scales')
INPUT_SHA = {'integer': '8a9ee5ca9782ed1d2bba317178a39bb2c4f434701075f2ebcea35af4f1be6338',
             'letter': '14480881b23197dd38b83201ef7a600b499246f7b976a03696c921ab1048eb63'}


def slots(i):
    if not 1 <= i <= 63:
        raise ValueError('Expected layer 1..63')
    return {name: (8*i+j, *WIDTHS[j]) for j, name in enumerate(d.PROJECTIONS)
            if j >= 4 or i % 4 != 3}


def parts(i, refs):
    for label, (slot, k, n) in slots(i).items():
        name = label if i % 4 != 3 or slot % 8 != 4 else 'self_attn.o_proj'
        keys = [f'{mix.LAYERS}{i}.{name}.{f}' for f in FIELDS]
        if [refs[key][0] for key in keys] != [[k, n//8], [k//128, n//8], [k//128, n]]:
            raise ValueError('Unexpected projection width')
        yield f'{slot}.awq', keys, (k*n//2, k*n//256, k*n//64)


def verify_layer(folder, i, refs):
    count = 0
    for name, keys, sizes in parts(i, refs):
        with (folder / name).open('rb') as f:
            for key, size in zip(keys, sizes):
                b = f.read(size)
                if len(b) != size or sha256(b).hexdigest() != refs[key][1]:
                    raise ValueError('Corrupt AWQ: ' + key)
                count += 1
            if f.read(1):
                raise ValueError('Trailing AWQ bytes')
    return count


@torch.inference_mode()
def prepare(source, folder):
    _, plan = mix.prepare(source)
    refs = mix.reference(mix.AUDIT)
    for name in mix.MS_FILES:
        mix.checked(source / name)
    folder.mkdir(parents=True, exist_ok=True)
    todo = {i for i in range(1,64) if not all((folder / p).exists() for p, _, _ in parts(i, refs))}
    rows = [r for r in plan if r['route'] == 'W4_G128' and int(r['source'].split('.')[3]) in todo]
    for label, tensors in mix.batches(source, rows):
        i = int(label)
        if mix.check_awq(tensors, refs) != 3*len(slots(i)):
            raise ValueError('Incomplete converted layer')
        for name, keys, _ in parts(i, refs):
            path = folder / name
            if path.exists():
                continue
            tmp = path.with_suffix('.part')
            with tmp.open('wb') as f:
                for key in keys:
                    f.write(d.probe.raw(tensors[key]))
            tmp.rename(path)
        del tensors
        print('Packed layer', i, flush=True)
    count = sum(verify_layer(folder, i, refs) for i in range(1,64))
    if count != len(refs) or count != 1320:
        raise ValueError('Missing packed fields')
    print('Verified', count, 'AWQ fields', flush=True)


def rotary(x, positions):
    # In a text-only sequence the three mRoPE positions are identical.
    freq = 1 / (10000000 ** (torch.arange(0, 64, 2).float() / 64))
    phase = (positions[:, None] * freq).repeat(1, 2)[:, None, :]
    a, b = x[..., :64].chunk(2, -1)
    rot = x[..., :64] * phase.cos().to(x.dtype) + torch.cat((-b, a), -1) * phase.sin().to(x.dtype)
    return torch.cat((rot, x[..., 64:]), -1)


def attention(x, w, cache):
    if cache is not None and len(x) != 1:
        raise ValueError('Only a single token may follow the prefill')
    offset = 0 if cache is None else len(cache[0])
    positions = torch.arange(offset, offset + len(x)).float()
    q, gate = F.linear(x, w['q_proj.weight']).view(len(x), 24, 512).chunk(2, -1)
    k = F.linear(x, w['k_proj.weight']).view(len(x), 4, 256)
    v = F.linear(x, w['v_proj.weight']).view(len(x), 4, 256)
    q = rotary(d.rms(q, w['q_norm.weight']), positions)
    k = rotary(d.rms(k, w['k_norm.weight']), positions)
    if cache is not None:
        k, v = (torch.cat((prior, new)) for prior, new in zip(cache, (k, v)))
    # Single-query decode sees the complete prefix, not just the first column.
    y = F.scaled_dot_product_attention(q.transpose(0, 1)[None],
                                       k.transpose(0, 1).repeat_interleave(6, 0)[None],
                                       v.transpose(0, 1).repeat_interleave(6, 0)[None],
                                       is_causal=cache is None and len(x) > 1)
    return (y[0].transpose(0, 1)*gate.sigmoid()).reshape(len(x), 6144), (k, v)


def layer(proc, i, h, w, cache, block=64):
    if i == 0:
        return layers.first(h, w, cache)
    live = d.Resident(proc, slots(i))
    if i % 4 != 3:
        y, state, _ = d.step(live, h, w, (block, True), cache)
        return y, state
    x, state = attention(d.rms(h, w['input_layernorm']), w, cache)
    y, = d.finish_layer(live, [h], [x], w)
    return y, state


@contextmanager
def dense(source):
    _, rows = mix.prepare(source)
    with ExitStack() as stack:
        files = {n: stack.enter_context(mix.safe_open(str(source / n), framework='pt', device='cpu'))
                 for n in mix.MS_FILES if n.endswith('.safetensors')}
        weights = [{} for _ in range(64)]
        extra = {}
        for row in rows:
            if row['route'] != 'BF16':
                continue
            key = row['source']
            value = files[row['shard']].get_tensor(key)
            if list(value.shape) != row['shape'] or value.dtype != torch.bfloat16:
                raise ValueError(key)
            if not key.startswith(mix.LAYERS):
                extra[key] = value
                continue
            idx, label = key[len(mix.LAYERS):].split('.', 1)
            label = label.removeprefix('linear_attn.').removeprefix('self_attn.')
            if idx != '0' and label in ('input_layernorm.weight', 'post_attention_layernorm.weight'):
                label = label.removesuffix('.weight')
            weights[int(idx)][label] = value
        yield weights, extra


@contextmanager
def engine(exe, folder, *, tune=False):
    with subprocess.Popen([str(exe.resolve(strict=True)), '--tune' if tune else '--stack'], cwd=folder,
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
        watchdog = Timer(3600 if tune else 1200, proc.kill)
        watchdog.start()
        try:
            yield proc
            proc.stdin.close()
            if proc.wait(timeout=15) or proc.stdout.read(1):
                raise RuntimeError('Unclean stack shutdown')
        finally:
            watchdog.cancel()
            if proc.poll() is None:
                proc.kill()


def encode(tokenizer, prompt):
    text = '<|im_start|>user\n' + prompt + '<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'
    ids = tokenizer.encode(text, add_special_tokens=False).ids
    if not 1 <= len(ids) <= 128:
        raise ValueError('Expected 1..128 tokens')
    return ids


def forward(proc, weights, extra, ids, caches, block=64):
    t0 = perf_counter()
    h = extra['model.language_model.embed_tokens.weight'][ids]
    trace = []
    for i, w in enumerate(weights):
        start = perf_counter()
        h, caches[i] = layer(proc, i, h, w, caches[i], block)
        elapsed = perf_counter()-start
        if h.shape != (len(ids), 5120) or not torch.isfinite(h).all():
            raise ValueError(f'Invalid hidden state at layer {i}')
        trace.append(dict(layer=i, seconds=elapsed, hidden=sha256(d.probe.raw(h)).hexdigest()))
        if i in (0, 3, 15, 31, 47, 63):
            print('Layer', i, round(perf_counter()-t0, 2), flush=True)
    x = d.rms(h[-1:], extra['model.language_model.norm.weight'])
    # Bound the transient memory of CPU matmul on laptops without BF16 hardware.
    scores = torch.cat([F.linear(x, part) for part in extra['lm_head.weight'].split(4096)], -1)[0].float()
    if scores.shape != (248320,) or not torch.isfinite(scores).all():
        raise ValueError('Invalid vocabulary output')
    return scores, dict(seconds=perf_counter()-t0, layers=trace, logits=sha256(d.probe.raw(scores)).hexdigest())


@torch.inference_mode()
def generate(proc, weights, extra, tok, prompt, limit):
    ids = encode(tok, prompt)
    caches, tokens, steps = [None]*64, [], []
    for _ in range(limit):
        scores, step = forward(proc, weights, extra, ids if not tokens else tokens[-1:], caches)
        token = int(scores.argmax())
        step['top_ids'] = scores.topk(5).indices.tolist()
        step['top_scores'] = scores.topk(5).values.tolist()
        steps.append(step)
        tokens.append(token)
        print('Generated', token, 'in', round(step['seconds'], 3), flush=True)
        if token in (248044, 248046):
            break
    return dict(prompt_sha256=sha256(prompt.encode()).hexdigest(), input_ids=ids,
                output_token_ids=tokens, response=tok.decode(tokens, skip_special_tokens=True).strip(),
                stopped=tokens[-1] in (248044, 248046), steps=steps,
                cache_sha256=[d.signatures([cache]) for cache in caches])


def runtime(exe):
    device, build = d.environment(exe)
    if 'RTX 4060 Laptop' not in device:
        raise ValueError('Unexpected local device')
    return dict(device=device, build=build, torch=str(torch.__version__), transformers=d.transformers.__version__,
                threads=torch.get_num_threads(), revision=mix.MS_REV, quantized=346, native_projections=440,
                layers=64, awq_fields=1320, implementation='InfiniLM W4Execution Marlin + CPU dense and attention',
                official_edge_verified=False, pure_infinilm=False,
                model_sha256={k:h for k, (_,h) in mix.MS_FILES.items() if k.endswith('.safetensors')})


def run(exe, source, folder, output):
    info = runtime(exe)
    if (output/'result.json').exists():
        raise FileExistsError(output)
    prepare(source, folder)
    tokenizer = Tokenizer.from_file(str(source / 'tokenizer.json'))
    output.mkdir(parents=True, exist_ok=True)
    with engine(exe, folder) as proc, dense(source) as (weights, extra):
        for name, prompt, limit in [('integer', CONTROL, 3), ('letter', MULTIPLE, 1)]:
            path = output / f'{name}.json'
            if path.exists():
                if json.loads(path.read_bytes())['runtime'] != info:
                    raise ValueError('Different runtime at resume')
                continue
            sample = generate(proc, weights, extra, tokenizer, prompt, limit)
            print(name, sample['response'], sample['output_token_ids'], flush=True)
            mix.write_json(path, dict(runtime=info, **sample))
    report = audit(output)
    mix.write_json(output / 'result.json', report)
    return report


def check_trace(step):
    rows = step['layers']
    if ([r['layer'] for r in rows] != list(range(64)) or not 0 < step['seconds'] < math.inf
            or not all(0 < r['seconds'] < math.inf for r in rows)
            or sum(r['seconds'] for r in rows) > step['seconds']
            or any(len(h) != 64 or len(bytes.fromhex(h)) != 32 for h in [step['logits'], *(r['hidden'] for r in rows)])):
        raise ValueError('Invalid layer trace')


def audit(output):
    results = {}
    info = None
    for name, prompt, length, expected in [('integer', CONTROL, 28, [19, 17, 248046]), ('letter', MULTIPLE, 49, [33])]:
        path = output / f'{name}.json'
        data = layers.text.read_json(path)
        info = info or data['runtime']
        tokens = data['output_token_ids']
        if (info != data['runtime'] or info['revision'] != mix.MS_REV or info['official_edge_verified'] is not False
                or info['model_sha256'] != {k:h for k, (_,h) in mix.MS_FILES.items() if k.endswith('.safetensors')}
                or [info[k] for k in ('layers','quantized','native_projections','awq_fields')] != [64,346,440,1320]
                or data['prompt_sha256'] != sha256(prompt.encode()).hexdigest() or len(data['input_ids']) != length
                or signature(data['input_ids']) != INPUT_SHA[name] or info['pure_infinilm'] is not False
                or 'RTX 4060 Laptop' not in info['device']
                or not tokens or len(tokens) != len(data['steps']) or len(data['cache_sha256']) != 64
                or any(len(pair) != 2 or any(len(h) != 64 or len(bytes.fromhex(h)) != 32 for h in pair)
                       for pair in data['cache_sha256'])):
            raise ValueError('Incomplete or mismatched model evidence')
        for token, step in zip(tokens, data['steps']):
            check_trace(step)
            scores = step['top_scores']
            if (len(step['top_ids']) != 5 or len(set(step['top_ids'])) != 5 or token != step['top_ids'][0]
                    or not all(math.isfinite(x) for x in scores) or len(scores) != 5
                    or scores != sorted(scores, reverse=True)):
                raise ValueError('Invalid top token scores')
        passed = (tokens == expected and data['response'] == ('42' if name == 'integer' else 'B')
                  and data['stopped'] is (name == 'integer'))
        results[name] = dict(tokens=tokens, passed=passed, sha256=mix.digest(path),
                             step_s=[r['seconds'] for r in data['steps']])
    return dict(runtime=info, cases=results, passed=all(r['passed'] for r in results.values()))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--exe', type=Path)
    parser.add_argument('--source', type=Path, default=MODEL)
    parser.add_argument('--pack', type=Path, default=PACK)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    args = parser.parse_args()
    torch.set_num_threads(4)
    if args.exe:
        result = run(args.exe, args.source, args.pack, args.output)
    else:
        result = audit(args.output)
        if result != layers.text.read_json(args.output / 'result.json'):
            raise ValueError('Changed generation record')
    print(json.dumps(result, indent=2))
    if not result['passed']:
        raise SystemExit(1)
