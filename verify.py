"""Replay the recorded experiments on CPU without a model download or a GPU."""
from hashlib import sha256
import json
from math import isclose, prod
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parent / 'agent_mvp'))

import edge_w4_agent as agent
import edge_w4_arrivals as arrivals
import edge_w4_batch as batch
import edge_w4_evolve as evolve
import edge_w4_native_agent as native
import edge_w4_paired as paired
import edge_w4_patch as patch
import c500_replay
import edge_w4_prefill as prefill
import edge_w4_resident as resident
import edge_w4_stack as stack
import edge_w4_text as text
import edge_w4_two_layers as layers
import mixed_awq as mix
import qwen_agent
from edge_w4_agent import read_json
from edge_w4_suite import digest, probe, samples
from w4_search import _judge


def require(ok, label):
    if not ok:
        raise ValueError('Evidence mismatch: ' + label)


def tuning():
    folder = native.ART / 'c500_tuning_20261218'
    src = folder / 'tuning'
    env = read_json(src / 'environment.json')
    saved = read_json(src / 'result.json')
    context = (folder / 'context.txt').read_bytes()
    require(digest(src / 'result.json') == env['result_sha256']
            and digest(src / 'baseline.py') == saved['source_sha256'] == env['sha256']['c500_awq.py']
            and sha256(context).hexdigest() == env['context_sha256']
            and digest(native.ART / 'qwen38_k_proj/reference.json') == env['sha256']['reference.json'],
            'C500 inputs')
    control, first, second = map(json.loads, (folder / 'generation.jsonl').read_bytes().splitlines())
    replies = iter([first, second])
    trials = [*saved['attempts'], saved['final']]
    require([t['seed'] for t in trials] == [44, 45, 46] and len(env['evaluations']) == 3, 'C500 seeds')
    measurements = iter(zip(trials, env['evaluations']))

    def reply(prompt):
        row = next(replies)
        require(row['stopped'] and sha256(prompt.encode()).hexdigest() == row['prompt_sha256'], 'feedback')
        return row['response']

    def measure(path, block):
        trial, evaluation = next(measurements)
        require(path.stem == evaluation['name'] and block == evaluation['block']
                and trial['seed'] == evaluation['seed'] and evaluation['exact']
                and digest(src / path.name) == evaluation['sha256']
                and set(evaluation['checks']) == set(qwen_agent.ROWS)
                and all(c['baseline_sha256'] == c['candidate_sha256'] and 0 <= c['relative_l2'] < probe.LIMIT
                        for c in evaluation['checks'].values()), 'C500 outputs')
        return trial

    # Generate from the recorded replies in an empty directory. Never import the archived GPU code.
    with TemporaryDirectory() as tmp:
        replay = qwen_agent.run(reply, measure, context.decode(), tmp, source=src / 'baseline.py')
        for name in ('triton_1024_w2', 'triton_1024_w4'):
            for ext in ('.py', '.diff'):
                require((Path(tmp) / (name + ext)).read_text(encoding='utf8') ==
                        (src / (name + ext)).read_text(encoding='utf8'), name + ext)
    for actual, expected in zip([*replay['attempts'], replay['final']], trials):
        # Python 3.12 and 3.9 sum the three floating-point row times slightly differently.
        a, b = actual.pop('paired_gain'), expected.pop('paired_gain')
        require(len(a) == len(b) == 9 and all(isclose(x, y, rel_tol=0, abs_tol=1e-12)
                                            for x, y in zip(a, b)), 'paired timings')
    require(replay == saved and saved['winner'] == env['winner'] == 'triton_1024_w2', 'C500 selection')
    print(f"C500 K projection: replayed 2 proposals, recheck latency down {saved['final']['latency_reduction']:.4%}")
    return control


def loading(control):
    patches = mix.HERE / 'infinilm_patch'
    record = read_json(patches / 'result.json')
    layout = read_json(native.ART / 'mixed_awq/layout.json')
    require(record['upstream'] == layout['upstream'] == native.HEAD
            and record['patch_sha256'] == digest(patches / 'qwen35_awq.patch')
            and layout['patch_sha256'] == digest(patches / 'qwen35_mixed.patch')
            and record['patched_tensors_matched'] == 12 and len(set(record['regressions']['rejected'])) == 25,
            'AWQ patches')
    folder = native.ART / 'c500_mixed_runtime_20261223_r4'
    data = read_json(folder / 'load.json')
    reply = read_json(folder / 'generation.jsonl')
    for path in (mix.HERE / 'c500_mixed_text.py', folder / 'c500_text.py', mix.HERE / 'c500_awq.py',
                 mix.HERE / 'mixed_awq.py', mix.PLAN, mix.AUDIT):
        require(digest(path) == data['sha256'][path.name], path.name)
    require(data['revision'] == probe.MS_REV and not data['native_w4'] and not data['edge_w4']
            and (data['layers'], data['shards'], data['quantized'], data['bf16_raw_matches']) == (64, 67, 346, 507)
            and data['awq_hash_matches'] == len(mix.reference(mix.AUDIT)) == 1320
            and len(read_json(mix.AUDIT)['success']) == 346, 'C500 text load')
    require(reply['matches_ct_control'] and reply['stopped'] and reply['response'] == '42'
            and reply['output_token_ids'] == [19, 17, 248046]
            and all(reply[k] == control[k] for k in ('prompt_sha256', 'input_tokens', 'output_token_ids',
                                                     'response', 'stopped')), 'CT vs mixed AWQ control')
    print('AWQ records: 12 tensors, 25 rejected cases; 346 modules. C500 64-layer control: 42')


def projections():
    rows = {m: [] for m in probe.ROWS}
    for seed, folder, ref in native.fixtures():
        record = read_json(folder / 'result.json')
        check = record['check']
        require(record['seed'] == seed and check['projection'] == mix.LAYERS + ref['label']
                and check['result_sha256'] == ref['result_sha256'] and check['all_passed']
                and [r['m'] for r in check['results']] == list(probe.ROWS)
                and max(r['worst_row_relative_l2'] for r in check['results']) == ref['worst_row_l2']
                and [samples(t['samples_us']) for t in record['timings']] == ref['timings'], str(folder))
        for r in check['results']:
            require(r['passed'] and 0 <= r['relative_l2'] <= probe.LIMIT
                    and 0 <= r['worst_row_relative_l2'] <= probe.LIMIT, ref['label'])
            rows[r['m']].append(r)
    for m, group in rows.items():
        print(f"Projection records M={m}: {len(group)} checks, max batch/row L2 "
              f"{max(r['relative_l2'] for r in group):.4%}/{max(r['worst_row_relative_l2'] for r in group):.4%}")


def rejected_candidates():
    bench = read_json(native.ART / 'metax_provider_dynamic_qkvz_benchmark_20261219.json')
    control = read_json(native.ART / 'metax_provider_dynamic_qkvz_correctness_20261219.json')
    require(bench['correctness_report_sha256'] == control['original_sha256']
            and len(bench['projections']) == len(control['projections']) == 4, 'provider controls')
    for name, p, ref in zip('qkvz', bench['projections'], control['projections']):
        trial, = p['attempts']
        require(p['projection'] == ref['projection'] == f'model.language_model.layers.0.linear_attn.in_proj_{name}'
                and p['decoded_sha256']['bf16'] == ref['decoded_sha256']
                and set(trial['checks']) == set(qwen_agent.ROWS)
                and all(c['exact'] and c['output_sha256'] == c['baseline_output_sha256']
                        and c['native_weight_sha256'] == ref['decoded_sha256'] for c in trial['checks'].values())
                and not trial['accepted'] and p['winner'] == p['baseline'], 'C500 ' + name)
        a, b = samples(trial['baseline_us']), samples(trial['candidate_us'])
        require(a == trial['baseline_median_us'] and b == trial['candidate_median_us']
                and _judge(trial.copy()) == trial['reason'] == 'row_regression', 'provider verdict')
        if name == 'q':
            print(f"C500 provider, Q M=1: {a['1']:.2f} -> {b['1']:.2f} us, rejected")

    pair = read_json(native.ART / 'edge_w4_pair_20261224_r2/summary.json')
    require(pair['winner'] == pair['baseline'] and [t['seed'] for t in pair['trials']] == list(native.SUITES),
            'QKV + Z coverage')
    for t in pair['trials']:
        a, b = t['checks']['baseline'], t['checks']['candidate']
        require(len(a) == len(b) == 4 and all(c['all_passed'] for c in a + b)
                and [c['projection'] for c in a] == [c['projection'] for c in b]
                and any(x['result_sha256'] != y['result_sha256'] for x, y in zip(a, b))
                and not t['exact'] and not t['accepted'] and t['reason'] == 'correctness_failed', 'QKV + Z outputs')
        for key in ('baseline_us', 'candidate_us'):
            samples(t[key])
        _judge(t)
        require(t['latency_reduction'] < 0, 'QKV + Z slowdown')
        print(f"QKV + Z seed {t['seed']}: unequal output hashes, latency up {-t['latency_reduction']:.2%}")

    mlp = read_json(paired.OUTPUT / 'mlp_control.json')
    require([r['seed'] for r in mlp['trials']] == list(native.SUITES)
            and not mlp['accepted'] and mlp['winner'] == 'separate_gate_up', 'MLP control')
    for row in mlp['trials']:
        ref = native.ART / 'edge_w4_mlp_20261224' / str(row['seed']) / 'native.bf16'
        require(row['packed_sha256'] == digest(ref) != row['separate_sha256']
                and row['deterministic_across_processes'] and not row['exact_between_paths']
                and row['different_bf16_values'] > 0 and not row['decision']['accepted']
                and row['decision']['reason'] == 'correctness_failed', 'MLP exactness')
        for side, role in [('separate', 'baseline'), ('packed', 'candidate')]:
            check = row[side + '_check']
            us = row['timing_samples_us'][side + '_us']
            require(check['all_passed'] and check['result_sha256'] == row[side + '_sha256']
                    and samples(us) and us == row['decision'][role + '_us'], 'MLP paired records')


def main():
    loading(tuning())
    projections()
    rejected_candidates()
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
    result = paired.audit(paired.OUTPUT)
    require(result == read_json(paired.OUTPUT / 'result.json') and not result['accepted'], 'same-process trial')
    print('Same-process patch, exact cases:', result['exact_cases'], 'accepted:', result['accepted'])
    for folder, two in [(batch.OUTPUT, False), (batch.TWO, True)]:
        result = batch.audit(folder, config, evidence, two)
        require(result == read_json(folder / 'result.json') and result['accepted'], folder.name)
        for name, item in result['results'].items():
            print(f"{result['scope'].split(';')[0]}, {name}: {item['decode_tokens']} decode tokens, "
                  f"{item['speedup']:.4f}x ({item['passing_pairs']}/9 pairs)")
    ref = arrivals.reference(config, evidence)
    result = arrivals.audit(arrivals.OUTPUT, ref)
    require(result == read_json(arrivals.OUTPUT / 'result.json') and result['accepted'], 'staggered requests')
    for name, item in result['results'].items():
        print(f"Staggered {name}, prefill included: {item['speedup']:.4f}x, regressions: {item['regressions']}")
    proposal = prefill.run(prefill.OUTPUT, ref)
    require(proposal == read_json(prefill.OUTPUT / 'result.json') and proposal['passed'] == 14
            and proposal['reason'] == 'correctness_failed' and not proposal['accepted']
            and proposal['failed']['zh_4'] == proposal['failed']['en_4'] == ['state0'], 'layer 0 cache rejection')
    print('Layer 0 prefill: block 8 rejected, 14/24 exact; two failures affected only the cache')
    retry = prefill.run(prefill.RETRY, ref, retry=True)
    require(retry == read_json(prefill.RETRY / 'result.json') and retry['block'] == 16
            and retry['passed'] == 24 and not retry['failed'], 'prefill feedback and retry')
    print('Layer 0 prefill: block 16, 24/24 exact, accepted:', retry['accepted'])
    for name, row in retry['timing']['results'].items():
        print(f"Prefill {name}: {row['speedup']:.4f}x, {row['passing_pairs']}/9 pairs, {row['reason']}, "
              f"regressions: {row['regressions']}")
    generation = stack.audit(stack.OUTPUT)
    require(generation == read_json(stack.OUTPUT / 'result.json') and generation['passed'] and
            digest(stack.OUTPUT / 'result.json') == 'b25fdba6be6b7bae8f8287b34cf4781c4efc9bf017e7e4e31c9f881cdd435826',
            '64-layer control generation')
    require(generation['cases']['integer']['tokens'] == read_json(
        native.ART / 'c500_mixed_runtime_20261223_r4/generation.jsonl')['output_token_ids']
        and generation['cases']['letter']['tokens'] == [read_json(prefill.RETRY/'rank.json')['top_ids'][0]],
        'C500 control tokens')
    print('64-layer hybrid: InfiniLM W4 + CPU, control tokens 42/EOS and B match C500')
    decision = evolve.audit(evolve.OUTPUT)
    require(decision == read_json(evolve.OUTPUT / 'result.json') and decision['accepted']
            and digest(evolve.OUTPUT/'result.json') == '5807023630d373a3b4604c2675f22daed2ebc8fa48a6afd7a82435b69623ea69'
            and digest(evolve.OUTPUT/'warmup.json') == '10cf5c7e45042089dc46b9fc1347c875e0eaaf3158e2b81323d908038c0d2776',
            'local model selection and paired timing')
    print(f"64-layer local trial: {decision['choice']} {decision['speedup']:.4f}x, {decision['passing_pairs']}/9 pairs")
    patched = patch.audit(patch.OUTPUT)
    require(patched == read_json(patch.OUTPUT / 'result.json') and patched['accepted']
            and digest(patch.OUTPUT/'result.json') == '3f16bab00fda9052a46f2eb5dda602c95e2da96055cebe38ac39ce81ec88ccde',
            'stream buffer patch and paired timing')
    print(f"Host buffer patch: {patched['speedup']:.4f}x, {patched['passing_pairs']}/9 pairs")
    for label, trial in [('short', c500_replay.audit()), ('multi-token', c500_replay.audit_long())]:
        print(f"C500 AWQ + BF16 {label}: latency down {trial['latency_reduction']:.4%}")
    record = native.ART / 'c500_native_20261226_r33/result.json'
    build = read_json(record)
    source = native.ART.parent / 'infinilm_patch'
    require(digest(record) == 'cebf49220d90aa76d477cd3a5a5ca1b3be8177cda9a3a7dabeafaef1affbb556'
            and build['stage'] == 'link_only' and build['device_run'] is False
            and build['patch'] == digest(source / 'metax_awq.patch')
            and build['provider'] == digest(source / 'metax_provider/provider.maca')
            and build['smoke'] == digest(source / 'metax_provider/w4_smoke.cpp'), 'MetaX build sources')
    print('InfiniLM MetaX: source digests match link-only record; no device result.')
    bridge = native.ART / 'c500_native_20261226_r34'
    require(digest(source / 'metax_provider/w4_bridge.cpp') == '1f19beaf7cd34f4afead21376990ff5866fbc498b5be8635fdf0b987d6ca535d'
            and digest(source / 'metax_provider/build_bridge.py') == '0c8151130af62c7f3d5fb1102bf893a86ac493b446682a67fa8c5ec925e576e2'
            and digest(mix.HERE / 'c500_bridge.py') == '0b90855950eb686b13ed9717a207737838c343073cde17c534142343a79706e9'
            and digest(mix.HERE / 'c500_vector.py') == '6a0ed5659c26dfa6d3c01a1e2cda87d0fe749c9e55e541a2ff6bce674290bb22',
            'MetaX W4Execution bridge sources')
    r34 = read_json(bridge / 'result.json')
    require(r34['stage'] == 'bridge_link_only' and r34['device_run'] is False
            and r34['source'] == digest(source / 'metax_provider/w4_bridge.cpp')
            and len(r34['objects']) == 20
            and all(r34['smoke'][k] == v for k, v in build.items() if k != 'executable')
            and digest(bridge / 'result.json') == 'f8bfb46958f9fc75dc15d1255fe1c3cbc1e0ad265597e8f9db68c1de28e01106',
            'MetaX W4Execution bridge record')
    print('InfiniLM W4Execution bridge: link-only record and source digests match; no device result.')
    raw = read_json(bridge / 'bytes.json')
    fields = mix.reference(mix.AUDIT)
    total = sum(prod(shape) * (2 if key.endswith('.scales') else 4)
                for key, (shape, _) in fields.items())
    require(digest(bridge / 'bytes.json') == 'a187a5430b2bc3d3d8daec81c24142c566a4d2ac6e6c7902fde027de459269fe'
            and raw['stage'] == 'cpu_raw_bytes' and raw['device_run'] is False
            and raw['official_edge_verified'] is False and raw['modules'] == 346
            and raw['fields'] == len(fields) == 1320 and raw['bytes'] == total == 11829637120,
            'C500 AWQ byte audit')
    print(f'CPU audit record: {len(fields)} AWQ fields, {total} bytes per layout; weights not reread.')
    print('PASS: offline evidence replay only. No contest-device performance claim.')


if __name__ == '__main__':
    main()
