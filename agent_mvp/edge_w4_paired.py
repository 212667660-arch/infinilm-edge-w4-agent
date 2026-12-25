"""Same-process W4 trial with an unchanged control and an independent MLP profile."""
import argparse
import json
from pathlib import Path
from statistics import median
import subprocess
import tempfile

import torch

import edge_w4_native_agent as native
from edge_w4_suite import LAYERS, digest, environment, invoke, probe, samples, write_json
from w4_search import MIN_GAIN, _judge

OUTPUT = native.ART / 'edge_w4_decoder_local_20261225_r19_paired'
BUILD = native.BUILD.with_name('build_mlp_pair.cmd')
EXE = 'test_w4_mlp_pair.exe'
STAGES = ('gate_up', 'activation', 'down')
SLOTS = ('baseline', 'control', 'candidate')
MLP = '1.mlp.gate_silu_up_down'


def build(folder):
    source = native.propose(folder)
    if digest(folder / 'candidate.patch') != digest(native.OUTPUT / 'candidate.patch'):
        raise ValueError('Expected the r18 candidate')
    # Only the extra method name differs from the proposed forward. Both use the same packed weights.
    dest = folder / 'layers/quantization'
    dest.mkdir(parents=True)
    header = (native.REPO / native.SOURCE).with_suffix('.hpp').read_text(encoding='utf8')
    start = header.index('    infinilm::runtime::Tensor forward(')
    end = header.index('    infinilm::runtime::Tensor forward_allreduce(')
    declaration = header[start:end].replace(' forward(', ' forward_trial(')
    (dest / 'w4_execution.hpp').write_text(header[:end] + declaration + header[end:], encoding='utf8')
    base, candidate = [(folder / s / 'w4_execution.cpp').read_text(encoding='utf8') for s in native.SIDES]
    block = candidate[candidate.index('Tensor W4Execution::forward('):candidate.rindex('} // namespace')]
    end = base.rindex('} // namespace')
    merged = base[:end] + block.replace('::forward(', '::forward_trial(', 1) + base[end:]
    (dest / 'w4_execution.cpp').write_text(merged, encoding='utf8')
    with (folder / 'build.log').open('xb') as log:
        subprocess.run([str(BUILD), 'paired'], cwd=folder, stdout=log, stderr=subprocess.STDOUT,
                       check=True, timeout=150)
    device, files = environment(folder / EXE)
    if device.split(',')[0] != 'NVIDIA GeForce RTX 4060 Laptop GPU':
        raise ValueError('Expected the local RTX 4060 Laptop')
    tests = native.REPO / 'test/native'
    paths = (BUILD, dest / 'w4_execution.cpp', dest / 'w4_execution.hpp',
             tests / 'w4_fixture.hpp', tests / 'w4_paired_test.cpp')
    return dict(device=device, proposal=source, files=files, sources={p.name: digest(p) for p in paths})


def cases():
    yield from native.fixtures()
    for seed in native.SUITES:
        path = native.ART / 'edge_w4_mlp_20261224' / str(seed)
        data = json.loads((path / 'result.json').read_bytes())
        if data['manifest']['seed'] != seed or data['repeat_sha256'] != data['output_sha256']:
            raise ValueError('Invalid MLP control')
        yield seed, path, dict(label=MLP, k=5120, n=34816, result_sha256=data['output_sha256'],
                               worst_row_l2=max(r['worst_row_relative_l2'] for r in data['checks']['results']))


def measure(folder):
    folder.mkdir(parents=True)
    data = dict(build=build(folder), records=[])
    for seed, path, ref in cases():
        label = ref['label']
        if label == MLP:
            info = json.loads((path / 'result.json').read_bytes())['manifest']
            if (digest(path / probe.INPUT) != info['fixture_sha256']
                    or digest(path / probe.REFERENCE) != info['reference_sha256']):
                raise ValueError('MLP fixture changed')
            fp32 = (path / probe.REFERENCE).read_bytes()
            width = ref['k']
        else:
            info, _, fp32 = probe.checked_fixture(path, LAYERS + label)
            if info['seed'] != seed or (info['k'], info['n']) != (ref['k'], ref['n']):
                raise ValueError('Unexpected projection fixture')
            width = ref['n']
        with tempfile.TemporaryDirectory(dir=folder) as tmp:
            out = Path(tmp) / 'shared.bf16'
            timing = invoke(folder / EXE, path, str(out), ref)
            check = probe.score(out.read_bytes(), fp32, width, label)
        if not check['all_passed'] or check['result_sha256'] != ref['result_sha256']:
            raise ValueError(f'Numerical regression: {seed} {label}')
        data['records'].append(dict(seed=seed, label=label, check=check, timing=timing))
        write_json(folder / 'samples.json', data)
        print(seed, label, 'matched', flush=True)


def decision(times):
    def compare(a, b):
        trial = dict(baseline_us=times[a], candidate_us=times[b])
        reason = _judge(trial)
        return dict(reason=reason, improvement=trial['improvement'],
                    passing_pairs=sum(g >= MIN_GAIN for g in trial['paired_gain']))

    a, b, c = SLOTS
    control = compare(a, b)
    vs_a, vs_b = compare(a, c), compare(b, c)
    drift = [abs(median(times[a][k]) / median(times[b][k]) - 1) for k in times[a]]
    return dict(control=control, vs_baseline=vs_a, vs_control=vs_b, median_control_gap=median(drift),
                max_control_gap=max(drift), noisy_cases=sum(d > MIN_GAIN for d in drift),
                accepted=abs(control['improvement']) < MIN_GAIN and max(drift) <= MIN_GAIN
                and vs_a['reason'] == vs_b['reason'] == 'accepted')


def audit(folder):
    data = json.loads((folder / 'samples.json').read_bytes())
    run = data['build']
    prior = json.loads((native.OUTPUT / 'samples.json').read_bytes())['source']
    tests = native.ROOT / 'native'
    if not tests.is_dir():
        tests = native.REPO / 'test/native'
    sources = (BUILD, tests / 'w4_fixture.hpp', tests / 'w4_paired_test.cpp')
    if (run['proposal'] != prior or digest(folder / 'candidate.patch') != prior['patch_sha256']
            or digest(native.BUILD) != prior['build_cmd_sha256']
            or set(run['sources']) != {*(p.name for p in sources), 'w4_execution.cpp', 'w4_execution.hpp'}
            or any(run['sources'][p.name] != digest(p) for p in sources)
            or not run['device'].startswith('NVIDIA GeForce RTX 4060 Laptop GPU,')
            or set(run['files']) != {EXE, 'infiniops.dll', 'infinirt.dll'}):
        raise ValueError('Wrong patch, source, build or device')
    expected = list(cases())
    if len(expected) != len(data['records']):
        raise ValueError('Incomplete paired suite')
    groups = {str(seed): {s: {} for s in SLOTS} for seed in native.SUITES}
    mlp = {}
    for (seed, _, ref), row in zip(expected, data['records']):
        label, check, timing = ref['label'], row['check'], row['timing']
        if ((row['seed'], row['label'], check['projection']) != (seed, label, label)
                or check['result_sha256'] != ref['result_sha256'] or not check['all_passed']
                or [x['m'] for x in check['results']] != list(probe.ROWS)
                or max(x['worst_row_relative_l2'] for x in check['results']) != ref['worst_row_l2']
                or any(not x['passed'] or not 0 <= x['relative_l2'] <= probe.LIMIT
                       or not 0 <= x['worst_row_relative_l2'] <= probe.LIMIT for x in check['results'])):
            raise ValueError('Changed paired output')
        if set(timing) != set(SLOTS + (STAGES if label == MLP else ())):
            raise ValueError('Wrong timing slots')
        medians = {name: samples(values) for name, values in timing.items()}
        if label == MLP:
            mlp[str(seed)] = dict(decision=decision(timing), median_us=medians)
        else:
            for slot in SLOTS:
                for m, values in timing[slot].items():
                    groups[str(seed)][slot][label + ':' + m] = values
    projections = {seed: decision(times) for seed, times in groups.items()}
    return dict(model_revision=probe.MS_REV, samples_sha256=digest(folder / 'samples.json'),
                min_gain=MIN_GAIN, exact_cases=len(expected) * len(probe.ROWS), projections=projections, mlp=mlp,
                accepted=all(x['accepted'] for x in projections.values())
                and all(x['decision']['accepted'] for x in mlp.values()), full_model=False, contest_edge_verified=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--measure', type=Path, help='Compile and run in a new folder')
    parser.add_argument('--audit', type=Path, default=OUTPUT)
    args = parser.parse_args()
    torch.set_num_threads(2)
    folder = (args.measure or args.audit).resolve()
    if args.measure:
        measure(folder)
    result = audit(folder)
    if args.measure:
        write_json(folder / 'result.json', result)
    elif result != json.loads((folder / 'result.json').read_bytes()):
        raise ValueError('Paired evidence changed')
    print(json.dumps(result, indent=2))
