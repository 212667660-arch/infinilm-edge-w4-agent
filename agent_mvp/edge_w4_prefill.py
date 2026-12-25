"""Ask for a bounded layer-0 prefill change using verified two-layer scheduling feedback."""
import argparse
import json
from pathlib import Path

import edge_w4_arrivals as arrivals
from edge_w4_agent import read_json, verify_rank
from edge_w4_batch import d, digest, layers, stream_inputs, text
from layer_proposal import OPTIONS

OUTPUT = d.ART / (text.ROOT + 'r23_prefill')
RETRY = d.ART / 'edge_w4_decoder_local_20261226_r24_prefill'


def request(ref, retry=False):
    previous = arrivals.audit(arrivals.OUTPUT, ref)
    if previous != read_json(arrivals.OUTPUT / 'result.json') or not previous['accepted']:
        raise ValueError('Missing verified staggered baseline')
    overlap, churn = [previous['results'][name]['median_us']['both'] / 1e6 for name in arrivals.ARRIVALS]
    feedback = ''
    choices = ['B', 'C', 'D']
    if retry:
        last = run(OUTPUT, ref)
        if (last != read_json(OUTPUT / 'result.json') or last['letter'] != 'B'
                or last['reason'] != 'correctness_failed'):
            raise ValueError('Unverified layer 0 rejection')
        failed = last['failed']
        cache_only = [k for k, fields in failed.items() if fields == ['state0']]
        feedback = (f'Layer 0 block 8 rejected: {len(failed)}/24 mismatches: {", ".join(failed)}. '
                    f'Only layer 0 cache differed for {", ".join(cache_only)}. ')
        choices.remove(last['letter'])
    options = ' '.join(f'{a}:{OPTIONS[a][0]}' for a in choices)
    return dict(prompt=f'Qwen W4 inference: batching two layers takes {overlap:.3f}s and {churn:.3f}s including prefill. '
                'Optimize CPU layer 0 delta-rule prefill, now padded to 64. Prefix lengths 1,4,8,15,22. '
                'Use the chosen block only when the prefix fits, else keep 64. Layer 1 block 8 changed state, '
                '16 and 32 passed. Need bitwise equal outputs and caches, then minimize time. '
                f'{feedback}Pick a layer 0 trial: {options}. Reply with one letter only.', choices=choices)


def run(folder, ref, exe=None, *, retry=False):
    req = request(ref, retry)
    rank = folder / 'rank.json'
    letter = verify_rank(read_json(rank), req)
    block = OPTIONS[letter][0]
    if exe:
        print('Model choice:', letter, block, flush=True)
    keys = [r['label'] + '_' + str(r['prefix']) for r in read_json(layers.STREAM / 'result.json')['runs']]
    if len(keys) != 24 or len(set(keys)) != 24:
        raise ValueError('Incomplete regression set')
    checks = folder / 'checks.json'
    timing = folder / 'timing'
    if exe and not checks.exists():
        exe = exe.resolve(strict=True)
        if d.environment(exe) != (ref['device'], ref['build']):
            raise ValueError('Unexpected resident runtime')
        embeddings, w0 = layers.load_first()
        jobs, _ = stream_inputs(keys, embeddings)
        ticks = arrivals.schedule(jobs, dict.fromkeys(keys, 0))
        with d.resident(exe) as live:
            _, rows = arrivals.play(live, w0, d.parameters(), ref['config'], jobs, ticks, 'prefill', block)
        d.write_json(checks, dict(block=block, rank_sha256=digest(rank), rows=rows))
    evidence = read_json(checks)
    _, targets = stream_inputs(keys)
    if (evidence['block'] != block or evidence['rank_sha256'] != digest(rank)
            or evidence['rows'].keys() != targets.keys()
            or any(evidence['rows'][k].keys() != targets[k].keys() for k in keys)):
        raise ValueError('Wrong rank or incomplete checks')
    failed = {k: [f for f in targets[k] if targets[k][f] != evidence['rows'][k][f]]
              for k in keys if evidence['rows'][k] != targets[k]}
    result = dict(letter=letter, block=block, rank_sha256=digest(rank), checks_sha256=digest(checks),
                  baseline_sha256=digest(arrivals.OUTPUT / 'result.json'), passed=len(keys)-len(failed),
                  failed=failed, accepted=False, full_model=False, contest_edge_verified=False)
    if failed:
        if timing.exists():
            raise ValueError('Timing not allowed after a correctness failure')
        result['reason'] = 'correctness_failed'
        return result
    if exe:
        print('Exact two-layer checks:', len(keys), flush=True)
    if exe and not timing.exists():
        arrivals.measure(exe, timing, ref, block)
    result['timing'] = arrivals.audit(timing, ref, block)
    result['accepted'] = result['timing']['accepted']
    result['reason'] = 'accepted' if result['accepted'] else 'timing_failed'
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--exe', type=Path)
    p.add_argument('--output', type=Path)
    p.add_argument('--retry', action='store_true', help='Verify r23 and pass its failures to r24')
    args = p.parse_args()
    args.output = args.output or (RETRY if args.retry else OUTPUT)
    ref = arrivals.reference(*text.setup())
    if not (args.output / 'rank.json').is_file():
        print(json.dumps(request(ref, args.retry)))
        raise SystemExit(1 if args.exe else 0)
    report = run(args.output, ref, args.exe, retry=args.retry)
    saved = args.output / 'result.json'
    if args.exe and not saved.exists():
        d.write_json(saved, report)
    elif report != read_json(saved):
        raise ValueError('Changed prefill decision')
    print(json.dumps(report, indent=2))
