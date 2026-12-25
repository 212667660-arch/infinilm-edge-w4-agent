"""Drive the real W4 layer with pinned Qwen scores. Resume at the first missing rank file."""
import argparse
import json
from hashlib import sha256
from pathlib import Path

import torch

import edge_w4_decoder as d
from fetch_qwen38 import MS_FILES, MS_REV, digest
from layer_proposal import OPTIONS, request, selected
from qwen_agent import _unique


def read_json(path):
    return json.loads(path.read_bytes(), object_pairs_hook=_unique)


def verify_rank(record, req):
    info = record['info']
    expected = {n: h for n, (_, h) in MS_FILES.items() if n.endswith('.safetensors')}
    sources = {n: sha256(Path(__file__).with_name(n).read_text(encoding='utf8').encode()).hexdigest()
               for n in ('layer_proposal.py', 'c500_text.py', 'qwen_w4.py', 'fetch_qwen38.py')}
    if (record['request'] != req or record['sources'] != sources or info['sha256'] != expected or
            (info['revision'], info['device'], info['parameters'], info['layers'], info['quantized']) !=
            (MS_REV, 'cpu', 26895998464, 64, 346) or record['native_w4'] is not False or
            record['token_ids'] != {a: [ord(a) - 33] for a in OPTIONS} or
            selected({'choices': list(OPTIONS)}, record['control']) != 'B' or record['top_ids'][0] != 33):
        raise ValueError('Invalid checkpoint, scoring request or arithmetic control')
    letter = selected(req, record['logits'])
    if letter != record['response']:
        raise ValueError('Response differs from highest allowed logit')
    return letter


def feedback(letter, trial):
    block = OPTIONS[letter][0]
    if trial['mismatches']:
        return f'block {block} rejected: outputs or cache differ at prefixes ' + ','.join(sorted(map(str, trial['mismatches'])))
    if trial['accepted'] and not trial['full_layer_repeat_equal']:
        return f'block {block} rejected: repeat changed'
    result = trial.get('recheck', trial)
    return f"block {block} {result['reason']}, CPU state speedup {1 + result['improvement']:.3f}x vs block {trial['incumbent'][0]}"


def measure(exe, fixture, folder, parent, choice, baseline):
    exe = exe.resolve(strict=True)
    device, build = d.environment(exe)
    if ('RTX 4060 Laptop' not in device or build != baseline['build'] or
            torch.__version__ != baseline['torch'] or d.transformers.__version__ != baseline['transformers'] or
            torch.get_num_threads() != baseline['search']['threads']):
        raise ValueError('Unverified local runtime')
    raw = (fixture / 'hidden.bf16').read_bytes()
    if sha256(raw).hexdigest() != d.INPUT_SHA:
        raise ValueError('Unexpected decoder input')
    x, weights = d.bf16(raw, 5120), d.parameters()
    ys, states, _, cases = d.decode(exe, x, weights, *parent)
    for p in d.PREFIXES:
        ref = baseline['runs'][str(p)]
        if sha256(d.probe.raw(ys[p])).hexdigest() != ref['sha256'] or states[p] != ref['state_sha256']:
            raise ValueError('Incumbent no longer matches verified layer')
    trial = d.evaluate_choice(exe, x, weights, parent, choice, (ys, states, cases), folder, d.references())
    trial.update(device=device, build=build, torch=torch.__version__, transformers=d.transformers.__version__)
    return trial


def drive(folder, search, rounds, exe=None, fixture=None):
    """Without an executable, only replay the requested number of completed rounds."""
    baseline = d.verified_choice(search, d.references())[1]
    if not 1 <= rounds <= len(OPTIONS):
        raise ValueError('Invalid number of rounds')
    if exe is not None:
        folder.mkdir(parents=True, exist_ok=True)
    history, winner = [], [64, False]
    for n in range(1, rounds + 1):
        req = request(history)
        prompt, log, path = (folder / f'{stem}{n}.json' for stem in ('request', 'rank', 'trial'))
        if exe is not None and not prompt.exists():
            d.write_json(prompt, req)
        if read_json(prompt) != req:
            raise ValueError(f'Stale prompt for round {n}')
        if not log.exists() and exe is not None and not path.exists():
            return dict(complete=False, waiting_for=str(log), request=str(prompt), history=history, winner=winner)
        letter = verify_rank(read_json(log), req)
        choice = list(OPTIONS[letter])
        if exe is not None and not path.exists():
            trial = measure(exe, fixture, folder, winner, choice, baseline)
            trial['rank_sha256'] = digest(log)
            d.write_json(path, trial)
        trial = read_json(path)
        if (trial['rank_sha256'] != digest(log) or trial['device'].split(',')[0] != baseline['device'].split(',')[0]
                or any(trial[key] != baseline[key] for key in ('build', 'torch', 'transformers'))):
            raise ValueError('Rank file or evaluation environment changed')
        if d.verified_promotion(trial, choice, winner):
            winner = choice
        if trial['mismatches']:
            for pre in d.PREFIXES:
                bad = (folder / f'chunk{choice[0]}_prefix{pre}.bf16').read_bytes()
                ref = (search / f'prefix{pre}.bf16').read_bytes()
                diff = d.difference(d.bf16(bad, 5120), d.bf16(ref, 5120))
                if diff != trial['layer_vs_baseline'][str(pre)]:
                    raise ValueError('Rejection evidence changed')
        history.append(dict(letter=letter, feedback=feedback(letter, trial), promoted=trial['promoted'],
                            rank_sha256=digest(log), trial_sha256=digest(path)))
    return dict(complete=True, scope='W4 layer 1: model-ranked choices, measured CPU state updates',
                model_revision=MS_REV, search_sha256=digest(search / 'result.json'), min_gain=d.MIN_GAIN,
                history=history, winner=winner, full_model=False, contest_edge_verified=False)


def corroborate(report, search, timing, holdout, replay):
    """Attach independently measured results only for the exact same configuration."""
    from agent_loop import audit_layer
    from edge_w4_holdout import audit
    measured = audit_layer(search, timing)
    held = audit(search, holdout, replay)
    config = [measured['config']['chunk_size'], measured['config']['conv4']]
    if (not report['complete'] or not measured['accepted'] or not held['accepted'] or
            report['winner'] != config or held['config'] != config or
            report['search_sha256'] != held['search_sha256']):
        raise ValueError('No matching layer timing and independent holdout for this winner')
    return dict(timing_sha256=digest(timing / 'layer_timing.json'), cpu_sha256=held['cpu_sha256'],
                native_holdout_sha256=held['holdout_sha256'], cases=len(held['runs']),
                max_relative_l2=held['max_relative_l2'], max_token_relative_l2=held['max_token_relative_l2'],
                speedup=measured['speedup'], timing_scope=measured['scope'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('search', type=Path)
    parser.add_argument('--rounds', type=int, default=2)
    parser.add_argument('--measure', type=Path, nargs=2, metavar=('EXE', 'FIXTURE'))
    parser.add_argument('--evidence', type=Path, nargs=3, metavar=('TIMING', 'HOLDOUT', 'REPLAY'))
    args = parser.parse_args()
    torch.set_num_threads(2)
    report = drive(args.folder, args.search, args.rounds, *(args.measure or []))
    path = args.folder / f'result{args.rounds}.json'
    if report['complete']:
        if path.exists() and read_json(path) != report:
            raise ValueError('Stored decision disagrees with replay')
        if args.measure and not path.exists():
            d.write_json(path, report)
        if args.evidence:
            report['independent_experiments'] = corroborate(report, args.search, *args.evidence)
    print(json.dumps(report, indent=2, allow_nan=False))
