"""Use the local 64-layer W4 model to select and verify a weight-transfer policy."""
import argparse
import json
import struct
from pathlib import Path
from time import perf_counter_ns

import torch

import edge_w4_stack as stack
from edge_w4_agent import read_json
from edge_w4_batch import compare, signature, samples
from layer_proposal import selected

OUTPUT = stack.d.ART / 'edge_w4_decoder_local_20261226_r26_evolve'
MODES = {'baseline': 0, 'A': 1, 'B': 2, 'C': 3, 'patched': 3}
CASES = [('integer', stack.CONTROL, 3), ('letter', stack.MULTIPLE, 1)]


def request(ref):
    if not ref['passed'] or ref != read_json(stack.OUTPUT / 'result.json'):
        raise ValueError('Missing verified generation')
    seconds = ref['cases']['integer']['step_s']
    prompt = (f'Optimize repeated Qwen W4 inference. First token {seconds[0]:.2f}s, next {sum(seconds[1:])/2:.2f}s. '
              'Each token reloads 11 GB across 440 projections. Spare GPU budget 3 GB. '
              'Choose fastest exact trial: A cache 4 layers (1.4 GB), B cache 8 layers (2.8 GB), '
              'C reuse CPU read buffer only. Answer only A, B or C.')
    return dict(prompt=prompt, choices=['A', 'B', 'C'])


def evidence(data):
    return dict(tokens=data['output_token_ids'], ids=data['input_ids'], stopped=data['stopped'],
                response=data['response'], caches=data['cache_sha256'],
                logits=[s['logits'] for s in data['steps']],
                layers=[[r['hidden'] for r in s['layers']] for s in data['steps']])


def switch(proc, key):
    mode = MODES[key]
    proc.stdin.write(struct.pack('<HH', mode, 65535))
    proc.stdin.flush()
    if proc.stdout.read(1) != bytes([mode]):
        raise RuntimeError('Missing native policy acknowledgement')


@torch.inference_mode()
def propose(model, req, path, info):
    proc, weights, extra, tok = model
    ids = stack.encode(tok, req['prompt'])
    indices = {k: tok.encode(k, add_special_tokens=False).ids for k in req['choices']}
    switch(proc, 'baseline')
    scores, trace = stack.forward(proc, weights, extra, ids, [None]*64)
    values = {k: float(scores[j]) for k, (j,) in indices.items()}
    name = selected(req, values)
    record = dict(runtime=info, request=req, input_ids=ids, token_ids=indices, logits=values,
                  choice=name, top_id=int(scores.argmax()), trace=trace)
    stack.mix.write_json(path, record)
    print('Local 64-layer proposal:', name, values, flush=True)
    return record


def validate(rank, req, info):
    stack.check_trace(rank['trace'])
    ref = read_json(stack.OUTPUT / 'result.json')['runtime']
    if (rank['request'] != req or rank['runtime'] != info or rank['choice'] != selected(req, rank['logits'])
            or rank['token_ids'] != {k: [ord(k)-33] for k in req['choices']}
            or any(info[key] != ref[key] for key in ('revision','model_sha256','layers','quantized','native_projections',
                                                     'threads','torch','transformers','awq_fields','official_edge_verified'))
            or not 1 <= len(rank['input_ids']) <= 128 or 'RTX 4060 Laptop' not in info['device']):
        raise ValueError('Invalid stack proposal')
    return rank['choice']


def reference():
    return {name: signature(evidence(read_json(stack.OUTPUT / (name+'.json')))) for name, _, _ in CASES}


def trial(model, key, expected, prompts):
    switch(model[0], key)
    cases = {}
    for name, prompt, limit in prompts:
        start = perf_counter_ns()
        data = stack.generate(*model, prompt, limit)
        us = (perf_counter_ns()-start)/1000
        digest = signature(evidence(data))
        cases[name] = dict(us=us, sha256=digest)
        if digest != expected[name]:
            return dict(side=key, cases=cases, mismatch=name)
    return dict(side=key, cases=cases)


def run(exe, source, folder, output):
    req = request(stack.audit(stack.OUTPUT))
    info = stack.runtime(exe)
    expected = reference()
    output.mkdir(exist_ok=True, parents=True)
    rank = output / 'rank.json'
    if (output / 'result.json').exists() or (output / 'mismatch.json').exists():
        raise FileExistsError('Use a new trial directory')
    stack.prepare(source, folder)
    tok = stack.Tokenizer.from_file(str(source/'tokenizer.json'))
    with stack.engine(exe, folder, tune=True) as proc, stack.dense(source) as (w, extra):
        model = (proc, w, extra, tok)
        proposal = read_json(rank) if rank.exists() else propose(model, req, rank, info)
        choice = validate(proposal, req, info)
        sides = ['baseline', choice]
        measure(model, output, info, sides, expected)
    result = audit(output)
    stack.mix.write_json(output/'result.json', result)
    return result


def measure(model, output, info, sides, expected, prompts=CASES, source='rank.json'):
    timing = output / 'samples.json'
    data = dict(runtime=info, reference=expected, trials=[])
    data[Path(source).stem+'_sha256'] = stack.mix.digest(output/source)
    if timing.exists():
        saved = read_json(timing)
        if dict(saved, trials=[]) != data or len(saved['trials']) > 9:
            raise ValueError('Cannot resume different experiment')
        data = saved
    for i in [-1, *range(len(data['trials']), 9)]:
        pair = []
        for key in sides[::1 if i % 2 == 0 else -1]:
            row = trial(model, key, expected, prompts)
            if 'mismatch' in row:
                stack.mix.write_json(output/'mismatch.json', dict(pair=i, **row))
                raise ValueError('Generation, logit, hidden state or cache changed')
            pair.append(row)
            print('Pair', i, key, {k: round(v['us']/1e6, 3) for k,v in row['cases'].items()}, flush=True)
        if i == -1:
            target = output/'warmup.json'
            if not target.exists():
                stack.mix.write_json(target, pair)
        else:
            data['trials'].append(pair)
            tmp = timing.with_suffix('.tmp')
            stack.mix.write_json(tmp, data)
            tmp.replace(timing)


def audit(output):
    req = request(stack.audit(stack.OUTPUT))
    path = output / 'rank.json'
    data = read_json(output/'samples.json')
    choice = validate(read_json(path), req, data['runtime'])
    return evaluate(output, ['baseline', choice], data)


def evaluate(output, sides, data, expected=None, source='rank.json'):
    baseline, choice = sides
    if expected is None:
        expected = reference()
    if ((output/'mismatch.json').exists() or data['reference'] != expected or len(data['trials']) != 9
            or data[Path(source).stem+'_sha256'] != stack.mix.digest(output/source)):
        raise ValueError('Incomplete or mismatched timing evidence')
    times = {side: {name: [] for name in expected} for side in sides}
    for i, pair in enumerate([read_json(output/'warmup.json'), *data['trials']], -1):
        if [r['side'] for r in pair] != sides[::1 if i % 2 == 0 else -1]:
            raise ValueError('Invalid trial order')
        for row in pair:
            if ('mismatch' in row or {k:v['sha256'] for k,v in row['cases'].items()} != expected
                    or any(type(v['us']) not in (int,float) or not 0 < v['us'] < float('inf')
                           for v in row['cases'].values())):
                raise ValueError('Changed output, logits or caches')
            if i >= 0:
                for key, v in row['cases'].items():
                    times[row['side']][key].append(v['us'])
    medians = {side:samples(times[side], expected) for side in sides}
    totals = {side:[sum(t) for t in zip(*times[side].values())] for side in sides}
    decision = compare(totals, *sides)
    slower = [k for k in expected if medians[choice][k] > medians[baseline][k]*(1+stack.d.MIN_GAIN)]
    return dict(choice=choice, median_us=samples(totals, sides), request_median_us=medians, **decision,
                regressions=slower, accepted=not slower and decision['reason']=='accepted',
                samples_sha256=stack.mix.digest(output/'samples.json'), official_edge_verified=False)


def verified_policy(output):
    result = audit(output)
    if read_json(output/'result.json') != result:
        raise ValueError('Changed tuning result')
    return result['choice'] if result['accepted'] else 'baseline'


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--exe', type=Path)
    p.add_argument('--source', type=Path, default=stack.MODEL)
    p.add_argument('--pack', type=Path, default=stack.PACK)
    p.add_argument('--output', type=Path, default=OUTPUT)
    args = p.parse_args()
    torch.set_num_threads(4)
    if args.exe:
        result = run(args.exe, args.source, args.pack, args.output)
    else:
        result = audit(args.output)
        if read_json(args.output/'result.json') != result:
            raise ValueError('Changed tuning result')
    print(json.dumps(result, indent=2))
