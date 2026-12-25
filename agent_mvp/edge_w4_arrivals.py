"""Replay staggered requests from empty caches, including prefill, on two resident layers."""
import argparse
import json
from pathlib import Path
from time import perf_counter_ns

import torch

import edge_w4_batch as batch
from edge_w4_batch import d, layers, text, digest, read_json, samples, signature

OUTPUT = d.ART / (text.ROOT + 'r22_arrivals')
ARRIVALS = {'overlap': {'zh_8': 0, 'en_1': 2, 'code_4': 5},
            'churn': {'en_8': 0, 'zh_4': 4, 'en_22': 7, 'code_15': 16}}
POLICIES = ('serial', 'both')


def schedule(jobs, arrivals):
    end = max(arrivals[k] + len(job) for k, job in jobs.items())
    return [{k: t - arrivals[k] for k in jobs if 0 <= t - arrivals[k] < len(jobs[k])}
            for t in range(end)]


@torch.inference_mode()
def play(live, w0, w, config, jobs, ticks, side, block=64):
    """New requests prefill separately. Only already-active streams may share projections."""
    caches0, caches, rows = {}, {}, {}
    xs, ys, gates = ({k: [] for k in jobs} for _ in range(3))
    starts, elapsed = {}, {}
    policy = 'both' if side == 'prefill' else side
    width = batch.LIMIT if policy == 'both' else 1
    start = perf_counter_ns()
    for tick in ticks:
        now = perf_counter_ns()
        active = []
        for k, i in tick.items():
            if i:
                active.append(k)
                continue
            starts[k] = now
            x, caches0[k] = layers.first(jobs[k][0], w0, block=block if side == 'prefill' else 64)
            y, caches[k], gate = d.step(live, x, w, config)
            xs[k].append(x)
            ys[k].append(y)
            gates[k].append(gate)
        for j in range(0, len(active), width):
            frames = {k: jobs[k][tick[k]] for k in active[j:j+width]}
            hidden, result = batch.advance(live, frames, caches, w, config, policy, w0, caches0)
            for k, (y, _, gate) in result.items():
                xs[k].append(hidden[k])
                ys[k].append(y)
                gates[k].append(gate)
            del result
        # Deliver at the tick boundary, then fingerprint and retire finished states.
        delivered = perf_counter_ns()
        for k, i in tick.items():
            if i == len(jobs[k]) - 1:
                elapsed[k] = (delivered - starts[k]) / 1000
                rows[k] = dict(state0=d.signatures([caches0.pop(k)]), state=d.signatures([caches.pop(k)]))
    us = (perf_counter_ns() - start) / 1000
    if caches or caches0 or rows.keys() != jobs.keys():
        raise ValueError('Incomplete request retirement')
    for k in jobs:
        rows[k].update(first_sha256=d.signatures([[torch.cat(xs[k])]])[0],
                       sha256=d.signatures([[torch.cat(ys[k])]])[0], gated=d.signatures([gates[k]]))
    return dict(side=side, us=us, request_us=elapsed, output_sha256=signature(rows)), rows


def reference(config, evidence):
    saved = batch.audit(batch.TWO, config, evidence, True)
    if (saved != read_json(batch.TWO / 'result.json') or not saved['accepted']
            or config != [16, True] or layers.audit(layers.STREAM, config, True) != read_json(layers.STREAM / 'result.json')):
        raise ValueError('Unverified two-layer policy')
    return {k: v for k, v in read_json(batch.TWO / 'samples.json').items() if k != 'groups'}


def measure(exe, folder, ref, block=64):
    exe = exe.resolve(strict=True)
    if d.environment(exe) != (ref['device'], ref['build']) or torch.__version__ != ref['torch'] or (
            d.transformers.__version__ != ref['transformers'] or torch.get_num_threads() != ref['threads']):
        raise ValueError('Unexpected local runtime')
    embeddings, w0 = layers.load_first()
    w = d.parameters()
    policies = POLICIES if block == 64 else ('both', 'prefill')
    folder.mkdir(parents=True)
    data = dict(runtime=ref, groups={})
    if block != 64:
        data['block'] = block
    with d.resident(exe) as live:
        for name, arrivals in ARRIVALS.items():
            jobs, targets = batch.stream_inputs(arrivals, embeddings)
            ticks = schedule(jobs, arrivals)
            group = data['groups'][name] = dict(arrivals=arrivals, ticks=ticks, trials=[])
            for i in range(-1, 9):
                for side in policies[::1 if i % 2 == 0 else -1]:
                    trial, rows = play(live, w0, w, ref['config'], jobs, ticks, side, block)
                    if rows != targets:
                        d.write_json(folder / 'mismatch.json', dict(group=name, side=side, rows=rows))
                        raise ValueError('Staggered request mismatch')
                    if i >= 0:
                        group['trials'].append(trial)
                d.write_json(folder / 'samples.json', data)
                print(name, 'verified', 'warmup' if i == -1 else i + 1, flush=True)


def audit(folder, ref, block=64):
    data = read_json(folder / 'samples.json')
    policies = POLICIES if block == 64 else ('both', 'prefill')
    if data['runtime'] != ref or set(data['groups']) != set(ARRIVALS) or data.get('block', 64) != block:
        raise ValueError('Unexpected runtime or workload')
    results = {}
    for name, arrivals in ARRIVALS.items():
        jobs, targets = batch.stream_inputs(arrivals)
        group = data['groups'][name]
        ticks = schedule(jobs, arrivals)
        trials = group['trials']
        order = [side for i in range(9) for side in policies[::1 if i % 2 == 0 else -1]]
        if (group['arrivals'] != arrivals or group['ticks'] != ticks
                or [r['side'] for r in trials] != order
                or any(r['output_sha256'] != signature(targets) or r['request_us'].keys() != jobs.keys()
                       for r in trials)):
            raise ValueError('Changed arrival, trial, output or cache')
        totals, requests = {}, {}
        for side in policies:
            runs = [r for r in trials if r['side'] == side]
            totals[side] = [r['us'] for r in runs]
            requests[side] = samples({k: [r['request_us'][k] for r in runs] for k in jobs}, jobs)
        medians = samples(totals, policies)
        if any(max(r['request_us'].values()) > r['us'] for r in trials):
            raise ValueError('A request outlasted its run')
        baseline, candidate = policies
        slower = [k for k in jobs if requests[candidate][k] > requests[baseline][k] * (1 + d.MIN_GAIN)]
        decision = batch.compare(totals, baseline, candidate)
        results[name] = dict(ticks=len(ticks), prefill_tokens=sum(int(k.split('_')[1]) for k in jobs),
                             decode_tokens=sum(len(job) - 1 for job in jobs.values()),
                             median_us=medians, request_median_us=requests, **decision,
                             regressions=slower, accepted=not slower and decision['reason'] == 'accepted')
    return dict(scope='Layers 0 and 1; fixed tick arrivals, prefill, cached decode, final state hashing; no load',
                samples_sha256=digest(folder / 'samples.json'), min_gain=d.MIN_GAIN, results=results,
                accepted=all(r['accepted'] for r in results.values()), full_model=False, contest_edge_verified=False)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--exe', type=Path)
    p.add_argument('--output', type=Path, default=OUTPUT)
    args = p.parse_args()
    ref = reference(*text.setup())
    if args.exe:
        measure(args.exe, args.output, ref)
    report = audit(args.output, ref)
    if args.exe:
        d.write_json(args.output / 'result.json', report)
    elif report != read_json(args.output / 'result.json'):
        raise ValueError('Arrival results changed')
    print(json.dumps(report, indent=2, allow_nan=False))
