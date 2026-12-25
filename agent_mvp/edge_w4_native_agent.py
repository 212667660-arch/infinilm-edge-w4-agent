"""Generate, build and judge one bounded InfiniLM edit. Default: replay saved timings."""
import argparse
import difflib
import json
from pathlib import Path
import subprocess
import tempfile

import torch

from agent_loop import AgentLoop
import edge_w4_suite as suite
from edge_w4_suite import probe, digest, write_json, LAYERS
from w4_search import MIN_GAIN, _judge

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / 'agent_mvp/artifacts'
OUTPUT = ART / 'edge_w4_decoder_local_20261225_r18_native'
REPO = ROOT / 'InfiniLM'
SOURCE = 'csrc/layers/quantization/w4_execution.cpp'
HEAD = 'a9bb25572831ecc299b6f3c8af178f4e62970c8f'
BUILD = ROOT / '_review_build/w4_cuda/build_stream.cmd'
EXE = 'test_w4_projection.exe'
SIDES = ('baseline', 'candidate')
PAIRS = 4
SUITES = {46: ('edge_w4_suite_20261224', '368fa1985d176ab2b09900a726b884400deb1de8b8e45ebd11631e6e5dd48c15'),
          97: ('edge_w4_suite_20261224_seed97', '2a9e448ae09a15a79c43e2c36780b9470bfa158474ebe9edbb7ad4c13a2772f1')}


def propose(folder):
    if (subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=REPO, text=True).strip() != HEAD or
            digest(REPO / SOURCE) != '09581d29fc5646ffef3772ca36841d298da6f0d704b57504055aade5c326ce84'):
        raise ValueError('Expected the pinned InfiniLM W4 implementation')
    src = (REPO / SOURCE).read_text(encoding='utf8')
    sites = {}
    for path, marker in [('csrc/layers/linear/base_linear.cpp', 'return w4_execution_->forward('),
                         (SOURCE, 'a = w4_detail::contiguous(runtime, input);'),
                         ('csrc/runtime/tensor/view.cc', 'return this->as_strided(new_shape, new_strides);')]:
        lines = (REPO / path).read_text(encoding='utf8').splitlines()
        sites[path] = [i for i, line in enumerate(lines, 1) if marker in line]
        if not sites[path]:
            raise ValueError('Missing call path: ' + marker)
    old = 'const auto out_view = output->view({m, n_});\n        const auto a_view = a->view({m, k_});'
    new = old.replace('= output->', '= output->ndim() == 2 ? output : output->').replace(
        '= a->', '= a->ndim() == 2 ? a : a->')
    edit = dict(path=Path(SOURCE).name, old=old, new=new)
    # Both local builds omit only the unused distributed entry point.
    single = src[:src.index('Tensor W4Execution::forward_allreduce')] + src[src.rindex('} // namespace'):]
    for side in SIDES:
        (folder / side).mkdir()
        (folder / side / edit['path']).write_text(single, encoding='utf8')
    AgentLoop._apply_patch(folder / 'candidate', dict(changes=[edit]))
    patch = folder / 'candidate.patch'
    patch.write_bytes(''.join(difflib.unified_diff(src.splitlines(True), src.replace(old, new).splitlines(True),
                                                  'a/' + SOURCE, 'b/' + SOURCE)).encode())
    subprocess.run(['git', 'apply', '--check', str(patch)], cwd=REPO, check=True)
    return dict(commit=HEAD, sites=sites, rule='Reuse dense rank-2 tensors; keep flattening other ranks',
                origin='built-in rule', upstream_sha256=digest(REPO / SOURCE), patch_sha256=digest(patch),
                build_cmd_sha256=digest(BUILD), single_gpu_only=True)


def build(folder):
    with (folder / 'build.log').open('xb') as log:
        subprocess.run([str(BUILD), 'trial'], cwd=folder, stdout=log, stderr=subprocess.STDOUT,
                       timeout=120, check=True)
    device, files = suite.environment(folder / EXE)
    if device.split(',')[0] != 'NVIDIA GeForce RTX 4060 Laptop GPU':
        raise ValueError('Unexpected local device')
    return dict(device=device, files=files, source_sha256=digest(folder / Path(SOURCE).name),
                objects={p.name: digest(p) for p in sorted(folder.glob('*.obj')) if p.name != 'w4_execution.obj'})


def fixtures():
    for seed, (name, expected) in SUITES.items():
        path = ART / name / 'summary.json'
        if digest(path) != expected:
            raise ValueError('Changed reference suite')
        summary = json.loads(path.read_bytes())
        if summary['seed'] != seed or [r['label'] for r in summary['projections']] != list(suite.LABELS):
            raise ValueError('Incomplete suite')
        for row in summary['projections']:
            yield seed, path.parent / row['label'], row


def measure(folder):
    folder.mkdir(parents=True)
    source = propose(folder)
    builds = {side: build(folder / side) for side in SIDES}
    print('Built and checked patch', flush=True)
    records = []
    for seed, path, ref in fixtures():
        label = ref['label']
        info, _, fp32 = probe.checked_fixture(path, LAYERS + label)
        if info['seed'] != seed:
            raise ValueError('Unexpected fixture seed')
        runs = []
        for i in range(PAIRS):
            for side in SIDES[::1 if i % 2 == 0 else -1]:
                with tempfile.TemporaryDirectory(dir=folder) as tmp:
                    out = Path(tmp) / 'output.bf16'
                    timing = suite.invoke(folder / side / EXE, path, str(out), info)
                    suite.samples(timing)
                    score = probe.score(out.read_bytes(), fp32, info['n'], LAYERS + label)
                    if not score['all_passed'] or score['result_sha256'] != ref['result_sha256']:
                        write_json(folder / 'failed.json', dict(seed=seed, label=label, side=side, score=score))
                        raise ValueError('Numerical regression')
                    runs.append(dict(side=side, us=timing, sha256=score['result_sha256'],
                                     worst=max(r['worst_row_relative_l2'] for r in score['results'])))
        records.append(dict(seed=seed, label=label, runs=runs))
        write_json(folder / 'samples.json', dict(source=source, builds=builds, records=records))
        print(seed, label, 'exact', flush=True)


def audit(folder):
    data = json.loads((folder / 'samples.json').read_bytes())
    a, b = [data['builds'][s] for s in SIDES]
    if (data['source']['commit'] != HEAD or digest(folder / 'candidate.patch') != data['source']['patch_sha256']
            or not a['device'].startswith('NVIDIA GeForce RTX 4060 Laptop GPU,') or a['device'] != b['device']
            or not a['objects'] or a['objects'] != b['objects'] or a['source_sha256'] == b['source_sha256']
            or a['files'][EXE] == b['files'][EXE]
            or any(a['files'][dll] != b['files'][dll] for dll in ('infiniops.dll', 'infinirt.dll'))
            or len(data['records']) != len(SUITES) * len(suite.LABELS)):
        raise ValueError('Incompatible source, builds or coverage')
    results = {}
    for (seed, _, ref), record in zip(fixtures(), data['records']):
        order = [s for i in range(PAIRS) for s in SIDES[::1 if i % 2 == 0 else -1]]
        if (record['seed'] != seed or record['label'] != ref['label'] or
                [r['side'] for r in record['runs']] != order):
            raise ValueError('Wrong fixture or pair order')
        trial = results.setdefault(str(seed), dict(baseline_us={}, candidate_us={}))
        for r in record['runs']:
            if r['sha256'] != ref['result_sha256'] or not 0 <= r['worst'] == ref['worst_row_l2'] <= probe.LIMIT:
                raise ValueError('Unverified native output')
            for m, val in suite.samples(r['us']).items():
                trial[r['side'] + '_us'].setdefault(ref['label'] + ':' + m, []).append(val)
    for trial in results.values():
        trial['reason'] = _judge(trial)
    return dict(scope='InfiniLM W4 forward only, 9 projections x 3 row counts per seed',
                model_revision=probe.MS_REV, samples_sha256=digest(folder / 'samples.json'),
                exact_cases=len(data['records']) * len(probe.ROWS), min_gain=MIN_GAIN, pairs=PAIRS,
                decisions=results, accepted=all(t['reason'] == 'accepted' for t in results.values()),
                full_model=False, contest_edge_verified=False)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--measure', type=Path, help='Build into a NEW folder on the configured Windows host')
    p.add_argument('--audit', type=Path, default=OUTPUT)
    args = p.parse_args()
    folder = (args.measure or args.audit).resolve()
    torch.set_num_threads(2)
    if args.measure:
        measure(folder)
    report = audit(folder)
    if args.measure:
        write_json(folder / 'result.json', report)
    elif json.loads((folder / 'result.json').read_bytes()) != report:
        raise ValueError('Decision or samples changed')
    print('exact', report['exact_cases'], 'accepted', report['accepted'])
    for seed, trial in report['decisions'].items():
        print(seed, trial['reason'], f"{trial['improvement']:+.3%}")
