"""Compare eight legacy streams, one new layer process and one resident layer process."""
import argparse
import json
import math
import zipfile
from contextlib import nullcontext
from hashlib import sha256
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import torch

import edge_w4_decoder as d
import edge_w4_text as text
from edge_w4_agent import read_json
from fetch_qwen38 import digest

OUTPUT = d.ART / (text.ROOT + 'r14_resident')
MODES = ('eight', 'one', 'reuse')


def measure(exe, folder, config, evidence):
    exe = exe.resolve(strict=True)
    device, build = d.environment(exe)
    if ('RTX 4060 Laptop' not in device or
            any(build[k] != evidence['build'][k] for k in ('infinirt.dll', 'infiniops.dll')) or
            torch.__version__ != evidence['torch'] or d.transformers.__version__ != evidence['transformers']):
        raise ValueError('Unexpected local runtime')
    weights = d.parameters()
    with zipfile.ZipFile(text.CPU) as z:
        inputs = {k: d.bf16(z.read(k + '_input.bf16'), 5120) for k in ('zh', 'en', 'code')}
    folder.mkdir(parents=True)
    record = dict(device=device, build=build, torch=torch.__version__, transformers=d.transformers.__version__,
                  threads=torch.get_num_threads(), config=config, cpu_sha256=text.CPU_SHA,
                  text_sha256=digest(text.OUTPUT / 'result.json'), runs={}, complete=False,
                  label='en', warmup=1, samples_us={k: [] for k in MODES})
    with d.resident(exe) as live:
        for label, x in inputs.items():
            expected = read_json(text.OUTPUT / (label + '_base.json'))['runs']
            ys, states, _, cases = d.decode(live, x, weights, *config, prefixes=text.schedule(len(x)))
            rows = []
            for p in ys:
                raw = d.probe.raw(ys[p])
                (folder / f'{label}_{p}.bf16').write_bytes(raw)
                rows.append(dict(prefix=p, sha256=sha256(raw).hexdigest(), gated=cases[p][1][:-2], state=states[p]))
            if rows != expected:
                raise ValueError(f'Resident projection mismatch: {label}')
            record['runs'][label] = rows
            d.write_json(folder / 'result.json', record)
            print('verified', label, len(rows), flush=True)

        x = inputs['en']
        for i in range(-1, 6):
            order = MODES[i % 3:] + MODES[:i % 3]
            for mode in (order[::-1] if i % 2 else order):
                start = perf_counter_ns()
                with (d.resident(exe) if mode == 'one' else nullcontext(exe if mode == 'eight' else live)) as backend:
                    ys, states, _, cases = d.decode(backend, x, weights, *config, prefixes=text.schedule(len(x)))
                us = (perf_counter_ns() - start) / 1000
                for r in record['runs']['en']:
                    p = r['prefix']
                    if (sha256(d.probe.raw(ys[p])).hexdigest() != r['sha256'] or
                            cases[p][1] != r['gated'] + r['state']):
                        raise ValueError(f'{mode} changed output or state at {p}')
                if i >= 0:
                    record['samples_us'][mode].append(us)
            d.write_json(folder / 'result.json', record)
            print('verified triple', i + 1, flush=True)
    record['complete'] = True
    d.write_json(folder / 'result.json', record)


def audit(folder, config, evidence):
    r = read_json(folder / 'result.json')
    if (r['complete'] is not True or r['warmup'] != 1 or r['label'] != 'en' or
            r['config'] != config or r['cpu_sha256'] != text.CPU_SHA or
            r['text_sha256'] != digest(text.OUTPUT / 'result.json') or
            r['device'].split(',')[0] != evidence['device'].split(',')[0] or
            r['threads'] != evidence['search']['threads'] or
            any(r[k] != evidence[k] for k in ('torch', 'transformers')) or
            any(r['build'][k] != evidence['build'][k] for k in ('infinirt.dll', 'infiniops.dll')) or
            set(r['runs']) != {'zh', 'en', 'code'} or set(r['samples_us']) != set(MODES)):
        raise ValueError('Incompatible layer measurements')
    for label, rows in r['runs'].items():
        if rows != read_json(text.OUTPUT / (label + '_base.json'))['runs']:
            raise ValueError('Output or cache mismatch')
        for row in rows:
            if digest(folder / f"{label}_{row['prefix']}.bf16") != row['sha256']:
                raise ValueError('Resident output changed')
    samples = r['samples_us']
    for a in samples.values():
        if len(a) != 6 or any(type(v) not in (float, int) or not math.isfinite(v) or v <= 0 for v in a):
            raise ValueError('Invalid resident samples')
    decisions = {}
    for before, after in [('eight', 'one'), ('one', 'reuse'), ('eight', 'reuse')]:
        pair = dict(baseline_us={'all': samples[before]}, candidate_us={'all': samples[after]})
        reason = d._judge(pair)
        decisions[f'{before}_to_{after}'] = dict(reason=reason, speedup=1 + pair['improvement'],
                                                reduction=pair['latency_reduction'])
    return dict(scope='Layer 1, English, 8 prefixes, CPU state + InfiniLM W4 projections',
                cases=sum(map(len, r['runs'].values())), config=config, build=r['build'],
                result_sha256=digest(folder / 'result.json'), full_model=False, contest_edge_verified=False,
                median_s={k: median(v) / 1e6 for k, v in samples.items()}, decisions=decisions)


def stream_check(exe, folder, report):
    """Round-robin 24 independent sequences, one actual layer call per frame."""
    exe = exe.resolve(strict=True)
    device, build = d.environment(exe)
    if ('RTX 4060 Laptop' not in device or build != report['build'] or
            any(v['reason'] != 'accepted' for v in report['decisions'].values())):
        raise ValueError('No verified resident speedup for this build')
    weights = d.parameters()
    runs = read_json(folder / 'result.json')['runs']
    with zipfile.ZipFile(text.CPU) as z:
        inputs = {name: d.bf16(z.read(name + '_input.bf16'), 5120) for name in runs}
    frames, expected, caches = {}, {}, {}
    for label, rows in runs.items():
        for row in rows:
            p = row['prefix']
            key = label, p
            sizes = [p] + [1] * (len(inputs[label]) - p)
            frames[key] = inputs[label].split(sizes)
            expected[key] = (d.bf16((folder / f'{label}_{p}.bf16').read_bytes(), 5120).split(sizes), row)
    checked = 0
    with d.resident(exe) as live:
        for i in range(max(map(len, frames.values()))):
            for key, seq in frames.items():
                if i >= len(seq):
                    continue
                output, caches[key], gate = d.step(live, seq[i], weights, report['config'], caches.get(key))
                targets, row = expected[key]
                if (d.probe.raw(output) != d.probe.raw(targets[i]) or
                        sha256(d.probe.raw(gate)).hexdigest() != row['gated'][i]):
                    raise ValueError(f'Interleaved frame mismatch: {key} step {i}')
                if i == len(seq) - 1 and d.signatures([caches[key]]) != row['state']:
                    raise ValueError(f'Interleaved cache mismatch: {key}')
                checked += 1
            if i == 0:
                wrong, _, _ = d.step(live, frames['zh', 4][1], weights, report['config'], caches['en', 4])
                mismatch = d.error(wrong, expected['zh', 4][0][1])
                if mismatch['relative_l2'] <= 2e-4:
                    raise ValueError('Swapped-cache control was not detected')
    return dict(result_sha256=report['result_sha256'], streams=len(frames), frames=checked,
                incremental=checked - len(frames), swapped_cache=mismatch, full_model=False,
                contest_edge_verified=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--exe', type=Path, help='Collect into a new folder; omit to audit')
    parser.add_argument('--stream', type=Path, help='Check incremental decoding with a verified build')
    parser.add_argument('--output', type=Path, default=OUTPUT)
    args = parser.parse_args()
    config, evidence = text.setup()
    ref = text.audit(text.OUTPUT)
    if not ref['accepted'] or ref != read_json(text.OUTPUT / 'result.json'):
        raise ValueError('Text regression gate failed')
    if args.exe:
        measure(args.exe, args.output, config, evidence)
    report = audit(args.output, config, evidence)
    path = args.output / 'verified.json'
    if args.exe:
        d.write_json(path, report)
    elif report != read_json(path):
        raise ValueError('Resident result disagrees with replay')
    print(json.dumps(report, indent=2, allow_nan=False))
    saved = args.output / 'stream.json'
    if args.stream:
        stream = stream_check(args.stream, args.output, report)
        if saved.exists() and stream != read_json(saved):
            raise ValueError('Incremental replay changed')
        if not saved.exists():
            d.write_json(saved, stream)
    if saved.exists():
        stream = read_json(saved)
        frames = sum(len(r['gated']) for rows in read_json(args.output / 'result.json')['runs'].values() for r in rows)
        if (stream['result_sha256'] != report['result_sha256'] or stream['streams'] != report['cases']
                or stream['frames'] != frames or stream['incremental'] != frames - report['cases']
                or not 2e-4 < stream['swapped_cache']['relative_l2'] < math.inf):
            raise ValueError('Invalid streaming evidence')
        print(json.dumps(stream, indent=2, allow_nan=False))
