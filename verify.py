"""Replay the recorded experiments on CPU without a model download or a GPU."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent / 'agent_mvp'))

import edge_w4_agent as agent
import edge_w4_native_agent as native
import edge_w4_resident as resident
import edge_w4_text as text
import edge_w4_two_layers as layers
from edge_w4_agent import read_json
from edge_w4_suite import digest, probe, samples


def require(ok, label):
    if not ok:
        raise ValueError('Evidence mismatch: ' + label)


def main():
    config, evidence = text.setup()
    for seed in native.SUITES:
        folder = native.ART / 'edge_w4_mlp_20261224' / str(seed)
        record = read_json(folder / 'result.json')
        out, ref = folder / 'native.bf16', folder / 'reference.f32'
        score = probe.score(out.read_bytes(), ref.read_bytes(), 5120, '1.mlp.gate_silu_up_down')
        require(record['manifest']['seed'] == seed and digest(ref) == record['manifest']['reference_sha256']
                and digest(out) == record['output_sha256'] == record['repeat_sha256']
                and score['all_passed'] and score == record['checks'] and
                samples(record['timing_samples_us'][0]) == record['median_us'], f'MLP {seed}')
    print('MLP: 2 seeds x 3 row counts verified against FP32')

    report = agent.drive(text.AGENT, text.SEARCH, 3)
    dirs = [native.ART / (text.ROOT + suffix) for suffix in ('r9_layer', 'r10_holdout', 'r11_compare')]
    report['independent_experiments'] = agent.corroborate(report, text.SEARCH, *dirs)
    require(report == read_json(text.AGENT / 'verified.json'), 'model choice and holdout')
    for item in report['history']:
        print(item['letter'], item['feedback'])
    print('Holdout cases:', report['independent_experiments']['cases'])

    check = text.audit(text.OUTPUT)
    require(check == read_json(text.OUTPUT / 'result.json') and check['accepted'], 'text regression')
    timing = text.audit_timing(text.OUTPUT, check)
    require(timing['accepted'], 'text timings')
    print(f"Exact text cases: {check['fixed_passed']}/24 -> {check['guarded_passed']}/24")
    result = resident.audit(resident.OUTPUT, config, evidence)
    require(result == read_json(resident.OUTPUT / 'verified.json'), 'resident')
    print('Layer 1 process timings (seconds):', result['median_s'])
    for folder, stream in [(layers.OUTPUT, False), (layers.STREAM, True)]:
        result = layers.audit(folder, config, stream)
        require(result == read_json(folder / 'result.json') and result['accepted'], folder.name)
        print(f"Layers 0-1, stream={stream}: {result['passed']}/24, worst token L2 {result['max_token']:.4%}")

    result = native.audit(native.OUTPUT)
    require(result == read_json(native.OUTPUT / 'result.json'), 'native verdict')
    print('Native patch, exact cases:', result['exact_cases'], 'accepted:', result['accepted'])
    for seed, trial in result['decisions'].items():
        print(f"Seed {seed}: {trial['improvement']:+.3%} ({trial['reason']})")
    print('PASS: offline evidence replay only. No full-model or contest-device performance claim.')


if __name__ == '__main__':
    main()
