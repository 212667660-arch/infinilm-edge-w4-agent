"""Compare serial and grouped one-token decoding on the same resident W4 process."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter_ns
import zipfile

import torch

import edge_w4_decoder as d
import edge_w4_resident as resident
import edge_w4_text as text
import edge_w4_two_layers as layers
from edge_w4_agent import read_json
from edge_w4_suite import digest, samples

OUTPUT = d.ART / (text.ROOT + 'r20_batch')
TWO = d.ART / (text.ROOT + 'r21_batch_layers')
MODES = ('serial', 'batched')
WORKLOADS = ('three', 'all')
PREFIXES = {'stream': (1, 4, 7), 'boundary': (15, 16, 17)}
LIMIT = 16


def signature(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def stream_inputs(keys, embeddings=None):
    jobs, targets = {}, {}
    for key in keys:
        p = int(key.split('_')[1])
        row = read_json(layers.STREAM / f'{key}.json')
        ids = row.pop('ids')
        targets[key] = row
        # Offline replay only needs frame counts, never the embedding weights.
        jobs[key] = range(len(ids) - p + 1) if embeddings is None else torch.stack(
            [embeddings[f'token.{t}'] for t in ids]).split([p] + [1] * (len(ids) - p))
    return jobs, targets


def inputs(workload, embeddings=None):
    """Use stored layer-0 outputs, including the incremental layer-0 path for three distinct texts."""
    if workload in PREFIXES:
        keys = [f'{label}_{p}' for label, p in zip(('zh', 'en', 'code'), PREFIXES[workload])]
        return stream_inputs(keys, embeddings)
    jobs, targets = {}, {}
    with zipfile.ZipFile(text.CPU) as archive:
        for label, pre in [('zh', 1), ('en', 4), ('code', 7)]:
            sequence = d.bf16(archive.read(label + '_input.bf16'), 5120)
            if workload == 'three':
                sequence = d.bf16((layers.STREAM / f'{label}_{pre}_0.bf16').read_bytes(), 5120)
                rows = [dict(prefix=pre, **read_json(layers.STREAM / f'{label}_{pre}.json'))]
            else:
                rows = read_json(resident.OUTPUT / 'result.json')['runs'][label]
            for r in rows:
                p = r['prefix']
                key = f'{label}_{p}'
                jobs[key] = sequence.split([p] + [1] * (len(sequence) - p))
                targets[key] = {k: r[k] for k in ('sha256', 'gated', 'state')}
    return jobs, targets


def schedule(jobs):
    # Interleave text families and reverse the order on alternate ticks to test cache routing.
    keys = sorted(jobs, key=lambda name: (int(name.split('_')[1]), name))
    return [[k for k in keys[::1 if i % 2 else -1] if i < len(jobs[k])]
            for i in range(1, max(map(len, jobs.values())))]


def order(i, two):
    if not two:
        return MODES[::1 if i % 2 == 0 else -1]
    sides = (*MODES, 'both')
    j = i % 3
    return sides[j:] + sides[:j]


def advance(live, frames, caches, w, config, side, w0=None, caches0=None):
    """Decode one tick; mutate only the caller's per-request cache maps."""
    if (not 1 <= len(frames) <= LIMIT or side not in (*MODES, 'both')
            or any(x.shape != (1, 5120) or x.dtype != torch.bfloat16 or caches.get(k) is None
                   or (w0 is not None and (caches0 is None or caches0.get(k) is None))
                   for k, x in frames.items())):
        raise ValueError('Unexpected decode group or policy')
    if w0 is not None:
        if side == 'both' and len(frames) > 1:
            h, states = layers.first(torch.cat(list(frames.values())), w0,
                                     [caches0[k] for k in frames], batched=True)
            frames = dict(zip(frames, h.split(1)))
        else:
            rows, states = zip(*(layers.first(x, w0, caches0[k]) for k, x in frames.items()))
            frames = dict(zip(frames, rows))
    batch = {k: (h, caches[k]) for k, h in frames.items()}
    if side != 'serial' and len(batch) > 1:
        result = d.batch_step(live, batch, w)
    else:
        result = {k: d.step(live, x, w, config, c) for k, (x, c) in batch.items()}
    if w0 is not None:
        caches0.update(zip(frames, states))
    caches.update((k, c) for k, (_, c, _) in result.items())
    return frames, result


@torch.inference_mode()
def run(live, w, config, jobs, initial, ticks, side, w0=None, initial0=None):
    caches = {k: row[1] for k, row in initial.items()}
    ys = {k: [row[0]] for k, row in initial.items()}
    gates = {k: [row[2]] for k, row in initial.items()}
    caches0 = None
    if w0 is not None:
        xs = {k: [row[0]] for k, row in initial0.items()}
        caches0 = {k: row[1] for k, row in initial0.items()}
    width = 1 if w0 is not None and side == 'serial' else LIMIT
    start = perf_counter_ns()
    for i, keys in enumerate(ticks, 1):
        for offset in range(0, len(keys), width):
            active = keys[offset:offset+width]
            frames = {k: jobs[k][i] for k in active}
            xs1, result = advance(live, frames, caches, w, config, side, w0, caches0)
            for k, (y, _, gate) in result.items():
                if w0 is not None:
                    xs[k].append(xs1[k])
                ys[k].append(y)
                gates[k].append(gate)
    us = (perf_counter_ns() - start) / 1000
    records = {k: dict(sha256=sha256(d.probe.raw(torch.cat(ys[k]))).hexdigest(),
                       gated=d.signatures([gates[k]]), state=d.signatures([caches[k]])) for k in jobs}
    if w0 is not None:
        for k in jobs:
            records[k].update(first_sha256=sha256(d.probe.raw(torch.cat(xs[k]))).hexdigest(),
                              state0=d.signatures([caches0[k]]))
    return us, records


@torch.inference_mode()
def measure(exe, folder, config, two=False):
    exe = exe.resolve(strict=True)
    device, build = d.environment(exe)
    if build != read_json(resident.OUTPUT / 'verified.json')['build'] or 'RTX 4060 Laptop' not in device:
        raise ValueError('Unexpected resident executable or GPU')
    w = d.parameters()
    embeddings, w0 = layers.load_first() if two else (None, None)
    folder.mkdir(parents=True)
    data = dict(device=device, build=build, threads=torch.get_num_threads(), torch=torch.__version__,
                transformers=d.transformers.__version__, config=config, max_batch=LIMIT, warmup=1, groups={})
    if two:
        data['sample_sha256'] = read_json(layers.SAMPLE.with_suffix('.json'))['sha256']
    with d.resident(exe) as live:
        for name in (PREFIXES if two else WORKLOADS):
            jobs, targets = inputs(name, embeddings)
            ticks = schedule(jobs)
            initial0 = {k: layers.first(frames[0], w0) for k, frames in jobs.items()} if two else None
            initial = {k: d.step(live, initial0[k][0] if two else frames[0], w, config)
                       for k, frames in jobs.items()}
            group = data['groups'][name] = dict(order_sha256=signature(ticks), trials=[])
            for i in range(-1, 9):
                for side in order(i, two):
                    us, rows = run(live, w, config, jobs, initial, ticks, side, w0, initial0)
                    if rows != targets:
                        failed = [k for k in targets if rows[k] != targets[k]]
                        d.write_json(folder / 'mismatch.json', dict(side=side, rows=rows, failed=failed))
                        raise ValueError(f'{name} {side}: failed {failed}')
                    if i >= 0:
                        group['trials'].append(dict(side=side, us=us, output_sha256=signature(rows)))
                d.write_json(folder / 'samples.json', data)
                print(name, 'verified', 'warmup' if i < 0 else i + 1, flush=True)


def compare(times, a, b):
    trial = dict(baseline_us={'decode': times[a]}, candidate_us={'decode': times[b]})
    reason = d._judge(trial)
    return dict(speedup=1 + trial['improvement'], reason=reason,
                passing_pairs=sum(g >= d.MIN_GAIN for g in trial['paired_gain']))


def audit(folder, config, evidence, two=False):
    data = read_json(folder / 'samples.json')
    reference = read_json(resident.OUTPUT / 'verified.json')
    workloads = PREFIXES if two else WORKLOADS
    if (data['config'] != config or data['max_batch'] != LIMIT or data['warmup'] != 1
            or data['build'] != reference['build'] or data['device'].split(',')[0] != evidence['device'].split(',')[0]
            or data['threads'] != evidence['search']['threads']
            or any(data[k] != evidence[k] for k in ('torch', 'transformers'))
            or (two and data['sample_sha256'] != read_json(layers.STREAM / 'runtime.json')['sample_sha256'])
            or set(data['groups']) != set(workloads)):
        raise ValueError('Unexpected batch measurements')
    results = {}
    for name in workloads:
        group = data['groups'][name]
        jobs, targets = inputs(name)
        ticks = schedule(jobs)
        expected_order = [s for i in range(9) for s in order(i, two)]
        expected = signature(targets)
        if (signature(ticks) != group['order_sha256'] or [r['side'] for r in group['trials']] != expected_order
                or any(r['output_sha256'] != expected for r in group['trials'])):
            raise ValueError('Changed batch order, output, gate or cache')
        times = {s: [r['us'] for r in group['trials'] if r['side'] == s] for s in order(0, two)}
        medians = samples(times, order(0, two))
        results[name] = dict(requests=len(jobs), decode_tokens=sum(map(len, ticks)),
                             projection_batches=sum((len(t) + LIMIT - 1) // LIMIT for t in ticks),
                             **{s + '_s': t / 1e6 for s, t in medians.items()},
                             **compare(times, 'serial', 'both' if two else 'batched'))
        if two:
            results[name].update(layer1_only=compare(times, 'serial', 'batched'),
                                 both_vs_layer1=compare(times, 'batched', 'both'))
    scope = 'Layers 0 and 1' if two else 'Layer 1 only'
    return dict(scope=scope + '; fixed arrivals, cached decode, excludes prefill and load',
                samples_sha256=digest(folder / 'samples.json'), results=results, min_gain=d.MIN_GAIN,
                accepted=all(r['reason'] == 'accepted' and (not two or r['both_vs_layer1']['reason'] == 'accepted')
                             for r in results.values()),
                full_model=False, contest_edge_verified=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--exe', type=Path, help='Measure the existing resident build in a new folder')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--two', action='store_true', help='Include BF16 layer 0 and compare three schedules')
    args = parser.parse_args()
    args.output = args.output or (TWO if args.two else OUTPUT)
    config, evidence = text.setup()
    if (config != [16, True] or resident.audit(resident.OUTPUT, config, evidence) !=
            read_json(resident.OUTPUT / 'verified.json') or layers.audit(layers.STREAM, config, True) !=
            read_json(layers.STREAM / 'result.json')):
        raise ValueError('Invalid reference runs')
    if args.exe:
        measure(args.exe, args.output, config, args.two)
    report = audit(args.output, config, evidence, args.two)
    if args.exe:
        d.write_json(args.output / 'result.json', report)
    elif report != read_json(args.output / 'result.json'):
        raise ValueError('Changed batch result')
    print(json.dumps(report, indent=2))
