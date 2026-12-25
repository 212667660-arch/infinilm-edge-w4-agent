"""Compare a frozen decoder choice to the original implementation on new inputs."""
import argparse
import json
import sys
import zipfile
from hashlib import sha256
from pathlib import Path

import torch

import edge_w4_decoder as d


CASES = ((173, 8), (401, 12), (997, 16))
CPU_SHA = 'eddde9f370364b902635f414bb9203e867515c3f235e6a2e00ab83864a56e00b'
CPU_ARCHIVE, CPU_FILE_SHA = d.reference_file(
    'c500_layer1_holdout_cpu_r11c_20261225.zip', CPU_SHA,
    '5fe57a19729febd750b5f7da764e541ea37c695163a9c2d6447d237c611434d9')


def audit(search, holdout, replay):
    """Recompute the held-out error from saved tensors. No model or GPU needed."""
    config, evidence = d.verified_choice(search, d.references())
    raw = (holdout / 'result.json').read_bytes()
    h = json.loads(raw)
    rep = json.loads((replay / 'replay.json').read_bytes())
    if (h['complete'] is not True or h['accepted'] is not True or rep['complete'] is not True or
            sha256(raw).hexdigest() != rep['holdout_sha256'] or
            sha256((search / 'result.json').read_bytes()).hexdigest() != h['search_sha256'] or
            config != h['config'] or config != rep['config'] or h['device'] != rep['device'] or
            rep['build'] != h['build'] or rep['threads'] != evidence['search']['threads'] or
            any(rep[k] != evidence[k] for k in ('build', 'torch', 'transformers')) or
            any(h[k] != evidence[k] for k in ('model_revision', 'native_w4', 'full_model', 'contest_edge_verified'))):
        raise ValueError('Holdout does not match the verified search and replay')
    if sha256(CPU_ARCHIVE.read_bytes()).hexdigest() != CPU_FILE_SHA:
        raise ValueError('Unexpected CPU reference archive')
    with zipfile.ZipFile(CPU_ARCHIVE) as archive, zipfile.ZipFile(d.REFERENCE_ZIP) as first:
        ref = json.loads(archive.read('result.json'))
        old = json.loads(first.read('result.json'))
        if (archive.testzip() or ref['complete'] is not True or ref['device'] != 'cpu' or
                ref['native_w4'] is not False or any(ref[k] != old[k] for k in ('model_revision', 'index',
                'architecture', 'torch', 'transformers', 'dense_bf16_sha256', 'bf16_sha256'))):
            raise ValueError('Wrong CPU reference weights or architecture')
        cases = [(s, n, p) for s, n in CASES for p in d.PREFIXES]
        for record in (ref, h):
            if [(r['seed'], r['length'], r['prefix']) for r in record['runs']] != cases:
                raise ValueError('Missing or reordered holdout case')
        rows = []
        for (seed, length, pre), r, c in zip(cases, h['runs'], ref['runs']):
            name = f'seed{seed}_pre{pre}.bf16'
            inp = (holdout / f'seed{seed}.bf16').read_bytes()
            actual = (replay / name).read_bytes()
            expected = archive.read('cpu_' + name)
            if not (len(inp) == len(actual) == len(expected) == length * 5120 * 2 and
                    sha256(inp).hexdigest() == r['input_sha256'] == c['input_sha256'] and
                    sha256(expected).hexdigest() == c['sha256'] and r['gated_equal'] is True and
                    r['state_sha256'] == r['candidate_state_sha256'] and r['passed'] is True and
                    sha256(actual).hexdigest() == r['candidate_sha256'] == r['baseline_sha256']):
                raise ValueError(f'Holdout tensor or metadata mismatch: {name}')
            x, y = d.bf16(actual, 5120), d.bf16(expected, 5120)
            err = d.error(x, y)
            token = ((x.float() - y.float()).norm(dim=-1) / y.float().norm(dim=-1).clamp_min(1e-12)).argmax()
            rows.append(dict(seed=seed, length=length, prefix=pre, worst_token_index=int(token), **err,
                             passed=max(err['relative_l2'], err['worst_token_relative_l2']) <= d.probe.LIMIT))
    return dict(scope='Layer index 1, synthetic holdouts: native W4 vs CPU dequantized BF16',
                model_revision=h['model_revision'], config=config, cpu_sha256=CPU_SHA,
                holdout_sha256=rep['holdout_sha256'], search_sha256=h['search_sha256'],
                full_model=False, contest_edge_verified=False, relative_l2_limit=d.probe.LIMIT,
                max_relative_l2=max(r['relative_l2'] for r in rows),
                max_token_relative_l2=max(r['worst_token_relative_l2'] for r in rows),
                accepted=all(r['passed'] for r in rows), runs=rows)


def main():
    if sys.argv[1:2] == ['--audit']:
        if len(sys.argv) != 5:
            raise SystemExit('usage: edge_w4_holdout.py --audit SEARCH HOLDOUT REPLAY')
        torch.set_num_threads(2)
        report = audit(*map(Path, sys.argv[2:]))
        print(json.dumps(report, indent=2, allow_nan=False))
        raise SystemExit(0 if report['accepted'] else 1)
    parser = argparse.ArgumentParser()
    parser.add_argument('exe', type=Path)
    parser.add_argument('search', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    config, evidence = d.verified_choice(args.search, d.references())
    exe = args.exe.resolve(strict=True)
    device, build = d.environment(exe)
    if ('RTX 4060 Laptop' not in device or build != evidence['build'] or
            evidence['torch'] != torch.__version__ or evidence['transformers'] != d.transformers.__version__ or
            torch.get_num_threads() != evidence['search']['threads']):
        raise RuntimeError('Unverified device, build or runtime')
    weights = d.parameters()
    args.output.mkdir(parents=True)
    report = dict(scope='Layer 1, synthetic holdout vs original native implementation only',
                  search_sha256=sha256((args.search / 'result.json').read_bytes()).hexdigest(),
                  model_revision=d.probe.MS_REV, device=device, build=build, native_w4=True,
                  full_model=False, contest_edge_verified=False, independent_cpu_reference=False,
                  config=config, complete=False, runs=[])
    for seed, length in CASES:
        hidden = d.probe.inputs(5120, seed)[:length].clone()
        raw = d.probe.raw(hidden)
        digest = sha256(raw).hexdigest()
        if digest == d.INPUT_SHA or hidden.shape != (length, 5120):
            raise ValueError('Invalid holdout')
        (args.output / f'seed{seed}.bf16').write_bytes(raw)
        base, states, _, cases = d.decode(exe, hidden, weights)
        other, caches, _, trials = d.decode(exe, hidden, weights, *config)
        for p in d.PREFIXES:
            ref, actual = d.probe.raw(base[p]), d.probe.raw(other[p])
            row = dict(seed=seed, length=length, prefix=p, input_sha256=digest,
                       baseline_sha256=sha256(ref).hexdigest(), candidate_sha256=sha256(actual).hexdigest(),
                       state_sha256=states[p], candidate_state_sha256=caches[p],
                       gated_equal=cases[p][1][:-2] == trials[p][1][:-2],
                       output=d.difference(other[p], base[p]))
            row['passed'] = row['gated_equal'] and states[p] == caches[p] and ref == actual
            report['runs'].append(row)
            (args.output / f'seed{seed}_pre{p}.bf16').write_bytes(actual)
            if not row['passed']:
                for label, data in [('baseline', ref), ('candidate', actual)]:
                    (args.output / f'seed{seed}_pre{p}_{label}.bf16').write_bytes(data)
        d.write_json(args.output / 'result.json', report)
        print(seed, length, [r['passed'] for r in report['runs'][-4:]], flush=True)
    report['complete'] = True
    report['accepted'] = all(r['passed'] for r in report['runs'])
    d.write_json(args.output / 'result.json', report)
    d.write_json(args.output / 'replay.json', dict(device=device, build=build, config=config,
                 torch=torch.__version__, transformers=d.transformers.__version__, threads=torch.get_num_threads(),
                 holdout_sha256=sha256((args.output / 'result.json').read_bytes()).hexdigest(), complete=True))
    if not report['accepted']:
        raise SystemExit('Some holdouts failed, keep original for unverified inputs')


if __name__ == '__main__':
    main()
