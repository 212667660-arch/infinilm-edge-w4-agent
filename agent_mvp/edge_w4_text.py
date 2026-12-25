"""Replay layer 1 on real tokenizer/embedding/layer-0 outputs from the pinned checkpoint."""
import argparse
import json
import math
import zipfile
from hashlib import sha256
from pathlib import Path

import torch

import edge_w4_decoder as d
from edge_w4_agent import drive, read_json
from fetch_qwen38 import digest

CPU_SHA = '7f751d84bc74e7300e6e979b14cb5a5c3994e3e252dc30962d66b20304f796c9'
CPU, CPU_FILE_SHA = d.reference_file('c500_layer1_text_r13_20261225.zip', CPU_SHA,
                                      'a16e477a144795e298ff5f079b335b9c44f7ed28090bf1c4b113eb85ec355a9c')
ROOT = 'edge_w4_decoder_local_20261225_'
SEARCH = d.ART / (ROOT + 'r7')
AGENT = d.ART / (ROOT + 'r12_agent')
OUTPUT = d.ART / (ROOT + 'r13_text')


def setup():
    torch.set_num_threads(2)
    config, evidence = d.verified_choice(SEARCH, d.references())
    result = drive(AGENT, SEARCH, 3)
    if (digest(CPU) != CPU_FILE_SHA or config != result['winner'] or result != read_json(AGENT / 'result3.json')):
        raise ValueError('Reference or agent decision mismatch')
    return config, evidence


def schedule(length):
    return (*d.PREFIXES, 15, 16, 17, length)


def runtime(exe):
    config, evidence = setup()
    exe = exe.resolve(strict=True)
    device, build = d.environment(exe)
    if ('RTX 4060 Laptop' not in device or build != evidence['build'] or
            torch.__version__ != evidence['torch'] or d.transformers.__version__ != evidence['transformers'] or
            torch.get_num_threads() != evidence['search']['threads']):
        raise ValueError('Wrong local runtime')
    print(device, config, flush=True)
    return exe, device, build, config, d.parameters()


def collect(exe, output):
    exe, device, build, config, weights = runtime(exe)
    output.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(CPU) as z:
        for label, data in json.loads(z.read('result.json'))['inputs'].items():
            hidden = d.bf16(z.read(label + '_input.bf16'), 5120)
            for side, choice in [('base', [64, False]), ('winner', config), ('guarded', config)]:
                name = label + '_' + side
                path = output / (name + '.json')
                if path.exists():
                    continue
                print('start', name, flush=True)
                ys, states, lost, cases = d.decode(exe, hidden, weights, *choice,
                                                  prefixes=schedule(len(hidden)), guard=side != 'winner')
                runs = []
                for p, y in ys.items():
                    file = output / f'{name}_{p}.bf16'
                    file.write_bytes(d.probe.raw(y))
                    runs.append(dict(prefix=p, sha256=digest(file), gated=cases[p][1][:-2], state=states[p]))
                record = dict(device=device, build=build, torch=torch.__version__, transformers=d.transformers.__version__,
                              threads=torch.get_num_threads(), input_sha256=data['input_sha256'], cpu_sha256=CPU_SHA,
                              config=choice, label=label, lost_cache=lost, runs=runs)
                if side == 'guarded':
                    record['chunks'] = [d.prefill_chunk(p, choice[0]) for p in ys]
                d.write_json(path.with_suffix('.tmp'), record)
                path.with_suffix('.tmp').replace(path)
                print('saved', name, len(runs), flush=True)


def audit(output):
    config, evidence = setup()
    rows = []
    with zipfile.ZipFile(CPU) as z, zipfile.ZipFile(d.REFERENCE_ZIP) as old:
        meta = json.loads(z.read('result.json'))
        ref = json.loads(old.read('result.json'))
        keys = ('model_revision', 'index', 'architecture', 'torch', 'transformers',
                'dense_bf16_sha256', 'bf16_sha256')
        if (not meta['complete'] or meta['native_w4'] or meta['device'] != 'cpu' or
                any(meta[k] != ref[k] for k in keys) or len(meta['runs']) != 24):
            raise ValueError('Wrong CPU reference')
        for label, data in meta['inputs'].items():
            n = data['length']
            prefixes = list(schedule(n))
            records = {}
            for side in ('base', 'winner', 'guarded'):
                record = read_json(output / f'{label}_{side}.json')
                if (record['device'].split(',')[0] != evidence['device'].split(',')[0] or
                        any(record[k] != evidence[k] for k in ('build', 'torch', 'transformers')) or
                        record['threads'] != evidence['search']['threads'] or record['label'] != label or
                        record['cpu_sha256'] != CPU_SHA or record['input_sha256'] != data['input_sha256'] or
                        record['config'] != ([64, False] if side == 'base' else config) or
                        not record['lost_cache']['relative_l2'] > 2e-4 or
                        [r['prefix'] for r in record['runs']] != prefixes):
                    raise ValueError(f'Invalid run: {label} {side}')
                if side == 'guarded' and record['chunks'] != [d.prefill_chunk(p, config[0]) for p in prefixes]:
                    raise ValueError('Wrong prefill schedule')
                records[side] = record['runs']
            for i, p in enumerate(prefixes):
                cpu = d.bf16(z.read(f'cpu_{label}_pre{p}.bf16'), 5120)
                row = dict(label=label, length=n, prefix=p, chunk=d.prefill_chunk(p, config[0]))
                for side, runs in records.items():
                    r = runs[i]
                    raw = (output / f'{label}_{side}_{p}.bf16').read_bytes()
                    if (len(raw) != n * 10240 or sha256(raw).hexdigest() != r['sha256'] or
                            len(r['state']) != 2 or len(r['gated']) != n - p + 1):
                        raise ValueError(f'Invalid output or cache: {label} {side} {p}')
                    x = d.bf16(raw, 5120)
                    err = d.error(x, cpu)
                    tok = (x.float() - cpu.float()).norm(dim=1) / cpu.float().norm(dim=1).clamp_min(1e-12)
                    if side == 'base':
                        base = x
                    delta = d.difference(x, base)
                    equal = (delta['byte_equal'] and r['state'] == records['base'][i]['state']
                             and r['gated'] == records['base'][i]['gated'])
                    row[side] = dict(**err, worst_token_index=int(tok.argmax()), exact=equal,
                                     changed=delta['changed'], state_equal=r['state'] == records['base'][i]['state'],
                                     gated_equal=r['gated'] == records['base'][i]['gated'],
                                     passed=equal and max(err['relative_l2'], err['worst_token_relative_l2']) <= d.probe.LIMIT)
                rows.append(row)
    return dict(scope='Layer 1, real layer-0 activations, local native W4 projections and CPU state',
                full_model=False, contest_edge_verified=False, model_revision=d.probe.MS_REV,
                cpu_sha256=CPU_SHA, winner=config, limit=d.probe.LIMIT,
                fixed_passed=sum(r['winner']['passed'] for r in rows),
                guarded_passed=sum(r['guarded']['passed'] for r in rows),
                max_relative_l2=max(r['guarded']['relative_l2'] for r in rows),
                max_token_relative_l2=max(r['guarded']['worst_token_relative_l2'] for r in rows),
                accepted=len(rows) == 24 and all(r['guarded']['passed'] for r in rows), runs=rows)


def benchmark(exe, output):
    exe, device, build, config, weights = runtime(exe)
    folder = output / 'en_timing'
    with zipfile.ZipFile(CPU) as z:
        hidden = d.bf16(z.read('en_input.bf16'), 5120)
    ys, states, _, cases = d.decode(exe, hidden, weights, *config, prefixes=schedule(len(hidden)))
    for r in read_json(output / 'en_base.json')['runs']:
        p = r['prefix']
        if (sha256(d.probe.raw(ys[p])).hexdigest() != r['sha256'] or
                cases[p][1] != r['gated'] + r['state']):
            raise ValueError('Timing input does not reproduce the baseline')
    folder.mkdir()
    d.write_json(folder / 'runtime.json', dict(device=device, build=build, threads=torch.get_num_threads(),
                 torch=torch.__version__, transformers=d.transformers.__version__, cpu_sha256=CPU_SHA))
    d.benchmark_layer(exe, hidden, weights, config, (ys, states, cases), folder)


def audit_timing(output, report):
    folder = output / 'en_timing'
    t = read_json(folder / 'layer_timing.json')
    runtime_info = read_json(folder / 'runtime.json')
    base = read_json(output / 'en_base.json')
    ps = list(schedule(22))
    if (not report['accepted'] or t['complete'] is not True or t['baseline'] != [64, False]
            or t['candidate'] != report['winner'] or t['input_sha256'] != base['input_sha256']
            or t['prefixes'] != ps or t['chunks'] != [d.prefill_chunk(p, t['candidate'][0]) for p in ps]
            or t['warmup_pairs'] != 1 or t['min_gain'] != d.MIN_GAIN
            or runtime_info['device'].split(',')[0] != base['device'].split(',')[0]
            or any(runtime_info[k] != base[k] for k in ('build', 'threads', 'torch', 'transformers', 'cpu_sha256'))):
        raise ValueError('Timing not bound to verified English run')
    for key in ('baseline_us', 'candidate_us'):
        a = t[key]
        if set(a) != {'all'} or len(a['all']) != 6 or any(
                type(v) not in (float, int) or not math.isfinite(v) or v <= 0 for v in a['all']):
            raise ValueError('Bad timing samples')
    checked = dict(t)
    checked['reason'] = d._judge(checked)
    if checked != t:
        raise ValueError('Timing summary differs from raw pairs')
    return dict(scope=t['scope'], baseline_s=t['baseline_median_us']['all'] / 1e6,
                guarded_s=t['candidate_median_us']['all'] / 1e6, speedup=1 + t['improvement'],
                latency_reduction=t['latency_reduction'], accepted=t['reason'] == 'accepted')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--exe', type=Path, help='Collect missing runs; omit for offline audit')
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--bench', action='store_true')
    args = parser.parse_args()
    if args.exe:
        collect(args.exe, args.output)
    report = audit(args.output)
    target = args.output / 'result.json'
    if target.exists() and read_json(target) != report:
        raise ValueError('Saved text decision differs from replay')
    if args.exe and not target.exists():
        d.write_json(target, report)
    print(json.dumps({k: v for k, v in report.items() if k != 'runs'}, indent=2, allow_nan=False))
    if args.bench:
        if not args.exe or not report['accepted']:
            parser.error('--bench requires --exe and a successful text audit')
        benchmark(args.exe, args.output)
    if (args.output / 'en_timing').exists():
        result = audit_timing(args.output, report)
        print(json.dumps(result, indent=2, allow_nan=False))
        if not result['accepted']:
            raise SystemExit(1)
    raise SystemExit(0 if report['accepted'] else 1)
