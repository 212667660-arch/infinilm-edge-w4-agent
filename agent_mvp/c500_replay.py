"""Recompute C500 decisions using only persisted measurements, without loading weights."""
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import median

from c500_holdout import QUESTIONS, check
from c500_long import QUESTIONS as LONG
from w4_search import _judge

ART = Path(__file__).resolve().parent / 'artifacts'
ROOT = ART / 'c500_vector_20261226'


def require(condition, name):
    if not condition:
        raise ValueError('C500 evidence mismatch: ' + str(name))


def read(path, expected=None):
    data = path.read_bytes()
    if expected:
        require(sha256(data).hexdigest() == expected, path.name)
    if path.suffix == '.jsonl':
        return [json.loads(line) for line in data.splitlines()]
    return json.loads(data)


def verify_load(folder, digest):
    load = read(folder / 'load.json', digest)
    require(load['device'] == 'MetaX C500' and not load['native_w4'] and not load['edge_w4']
            and [load[k] for k in ('layers','shards','quantized','awq_hash_matches','bf16_raw_matches')]
            == [64,67,346,1320,507] and load['revision'] == '687c9f992120467f0b0a1b026697b3588921eee0', folder.name)


def verdict(result, saved):
    # Python 3.12 uses a more accurate float sum than 3.9. Only derived ratios may differ.
    a, b = result['paired_gain'], saved['paired_gain']
    require(len(a) == len(b) == 9 and all(math.isclose(x,y,rel_tol=0,abs_tol=1e-12) for x,y in zip(a,b)), 'paired gains')
    require(dict(result,paired_gain=b)==saved and result['reason']=='accepted', 'final verdict')


def probe(root):
    choices = {}
    for name, count, digest in [('gemv01', 15, 'ca4e7bf4f3cb64b08d8ea8f6751dbced769250f8fe3947bd32c63e348542627d'),
                                ('gemv02', 30, '6dd52d9880df7fb5087a18f9a258b86ea73ed14f15660058b3852fc620bf1f6f'),
                                ('vector01', 25, '521e50e2efa0192c360a5e43aa471120a4b44db3d789073a01276872cdb7d881')]:
        data = read(root/name/'probe.json', digest)
        require(len(data['rows']) == count and data['device'] == 'MetaX C500', name)
        for row in data['rows']:
            timing = {k:row[k] for k in ('baseline_us','candidate_us')}
            require(all(len(t['1']) == 9 and all(math.isfinite(x) and x>0 for x in t['1']) for t in timing.values()), name)
            reason = _judge(timing)
            require(reason == row['reason'] and (reason == 'accepted') == (name == 'vector01'), row['label'])
            if name == 'vector01':
                require(row['changes'] == row['l2'] == 0, 'vector output')
                choices.setdefault((row['tile'],row['warps']),{})[row['label']] = median(row['candidate_us']['1'])
    return choices


def audit(root=ROOT):
    home = root.parent / 'c500_holdout_20261226'
    verify_load(home, 'b6d18c32a1969f516211cef713941a302c8a0676d7d3759c30800bb7e9352458')
    holdout = read(home/'generation.jsonl', '8ba9f195d71b9a599e87797c2201a0be5c55cdc7251832cd4eda713c48ed9e07')
    require([row['case'] for row in holdout] == list(QUESTIONS) and all(check(r['case'],r) for r in holdout), 'held-out tokens')
    choices = probe(root)
    folder = root/'r30_c500_01'
    verify_load(folder, '5565ece19f5627f69652ea7c2c6fdfdaff5600092e75cf93af86d86469e2ff46')
    rank = read(folder/'rank.json', 'eba42bcbab88e896dce27fe5f0a9e60a11c48e9ca9fc79f32006921d47d1965f')
    options = {'A':(128,2),'B':(256,4),'C':(512,4)}
    for k, cfg in options.items():
        timings = choices[cfg]
        require(len(timings)==5 and f'{k}: pack {cfg[0]}, warps {cfg[1]}, total {sum(timings.values()):.1f} us' in rank['prompt'], 'feedback')
    require(max(rank['logits'],key=rank['logits'].get)==rank['choice']=='C' and tuple(rank['config'])==options['C'], 'decision')
    trials = read(folder/'samples.json', 'a80341ecb5918250db5131a762ed7ae345531520127d65daeedfcdcb9dd03cd0')
    warmup = read(folder/'warmup.json', '3986e38a0977e02a0f2b1465bb2c16605bbc8be275a206b680551b417cc68c84')
    require(len(trials)==9, 'missing trials')
    sides = ['baseline','candidate']
    result = {s+'_us':{k:[] for k in QUESTIONS} for s in sides}
    for i,pair in enumerate([warmup,*trials],-1):
        require([r['side'] for r in pair]==sides[::1 if i%2==0 else -1], 'pair order')
        for r in pair:
            require(set(r['cases'])==set(QUESTIONS), 'missing request')
            for k,row in r['cases'].items():
                require(check(k,row) and row['input_tokens']==holdout[list(QUESTIONS).index(k)]['input_tokens']
                        and 0 < row['us'] < math.inf, k)
                if i>=0:result[r['side']+'_us'][k].append(row['us'])
    result['reason'] = _judge(result)
    result.update(verified_modules=346,config=rank['config'],native_w4=False,official_edge_verified=False)
    saved = read(folder/'result.json','4cf80b864d55b345400bdd986e5073141c4745c071073cc0a8c5ec0cc35e4f32')
    verdict(result,saved)
    return result


def long_timings(trials, tokens):
    order = [(i, side) for i in range(-1, 9) for side in
             (('candidate', 'baseline') if i % 2 else ('baseline', 'candidate'))]
    require([(t['pair'], t['side']) for t in trials] == order, 'missing or reordered trial')
    result = {s: {k: [] for k in LONG} for s in ('baseline_us', 'candidate_us')}
    for trial in trials:
        require(list(trial['rows']) == list(LONG), 'request order')
        for key, (prompt, answer) in LONG.items():
            r = trial['rows'][key]
            ids = r['output_token_ids']
            require(r['prompt_sha256'] == sha256(prompt.encode()).hexdigest()
                    and r['input_tokens'] == (47 if key == 'python' else 41)
                    and r['response'] == answer and r['correct'] is True
                    and ids == tokens[key] and ids[-1:] == [248046] and 248046 not in ids[:-1]
                    and r['stopped'] is True, key + ' generation')
            require(all(0 < r[k] < math.inf for k in ('us', 'first_token_s', 'decode_s'))
                    and (r['first_token_s'] + r['decode_s']) * 1e6 <= r['us'], key + ' time')
            if trial['pair'] >= 0:
                result[trial['side'] + '_us'][key].append(r['us'])
    result['reason'] = _judge(result)
    return result


def audit_long(root=ROOT):
    folder = root / 'r31_long01'
    verify_load(folder, '0c3f1c54d797803c50604e62cd49eaebecd2f9195de740d77c413bafc38a9aab')
    saved = read(folder / 'result.json', '96d3b0fcefc4347a4b113cd0d6176c48eff7468cd982a28abd8e603dd0ab3558')
    trials = read(folder / 'trials.jsonl', saved['trials_sha256'])
    result = long_timings(trials, saved['tokens'])
    result.update(tokens={k: trials[0]['rows'][k]['output_token_ids'] for k in LONG},
                  task_correct={k: True for k in LONG}, trials_sha256=saved['trials_sha256'])
    verdict(result, saved)
    return result


if __name__=='__main__':
    print('C500 measured four-request latency reduction:',format(audit()['latency_reduction'],'.4%'))
    print('C500 independent multi-token latency reduction:',format(audit_long()['latency_reduction'],'.4%'))
