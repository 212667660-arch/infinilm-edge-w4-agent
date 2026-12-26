"""Choose a bounded buffer edit from r26 feedback, compile it separately and replay both sides."""
import argparse
import difflib
from hashlib import sha256
import json
from pathlib import Path
import subprocess

import torch

from agent_loop import AgentLoop
import edge_w4_evolve as evo
from edge_w4_evolve import read_json, stack

OUTPUT = stack.d.ART / 'edge_w4_decoder_local_20261226_r27_patch'
ROOT = stack.d.ART.parents[1]
BUILD = ROOT / '_review_build/w4_cuda/build_tune.cmd'
NAME = 'w4_projection_test.cpp'
SOURCE = ROOT / 'native' / NAME if (ROOT / 'native' / NAME).exists() else ROOT / 'InfiniLM/test/native' / NAME
SOURCE_SHA = '1fc872ffbd83413ba62fcd4812ce6902c3bfa9a1b495fbbb17cc29bbb51469f7'


def request():
    parent = evo.verified_policy(evo.OUTPUT)
    result = read_json(evo.OUTPUT / 'result.json')
    keep = {'baseline': 0, 'A': 4, 'B': 8}[parent]
    timing = result['median_us']
    msg = (f'Qwen W4: {timing["baseline"]/1e6:.2f}s baseline, {timing[result["choice"]]/1e6:.2f}s trial, '
           f'{result["passing_pairs"]}/9 wins. Keep {keep} GPU layers. Streaming weights allocates and zeros a '
           'host vector for every file. Reuse one 45 MiB buffer. Optimize latency while preserving all outputs. '
           'A: MLP files only. B: all streamed files. Answer only A or B.')
    return parent, dict(prompt=msg, choices=['A','B'])


def edit(parent, choice):
    raw = SOURCE.read_text(encoding='utf8').rstrip() + '\n'
    if sha256(raw.encode()).hexdigest() != SOURCE_SHA:
        raise ValueError('Native entry changed')
    start = raw.index('const size_t keep = ')
    end = raw.index('\n', raw.index('current = load_slot(', start))
    old = raw[start:end]
    keep = {'baseline': 0, 'A': 4, 'B': 8}[parent]
    predicate = {'A': 'mode == 3 && id % 8 >= 5', 'B': 'mode == 3'}[choice]
    new = old.replace('mode == 2 ? 8 : 0;', f'mode == 2 ? 8 : mode == 3 ? {keep} : 0;')
    new = new.replace('mode == 3 ? &scratch', predicate+' ? &scratch')
    if old == new or raw.count(old) != 1:
        raise ValueError('No unique optimization')
    patched = raw.replace(old, new)
    patch = ''.join(difflib.unified_diff(raw.splitlines(True), patched.splitlines(True), 'a/'+NAME, 'b/'+NAME))
    return raw, dict(path=NAME, old=old, new=new), patched, patch


def build(output, parent, choice):
    raw, change, patched, patch = edit(parent, choice)
    target = output / 'candidate'
    binary = target / 'test_w4_projection.exe'
    record = output / 'build.json'
    if record.exists():
        if (read_json(record)['runtime'] != stack.runtime(binary) or
                (target / NAME).read_text(encoding='utf8') != patched or
                (output/'candidate.patch').read_text(encoding='utf8') != patch):
            raise ValueError('Changed compiled candidate')
        return binary
    target.mkdir()
    (target / NAME).write_bytes(raw.encode())
    AgentLoop._apply_patch(target, {'changes': [change]})
    if (target / NAME).read_text(encoding='utf8') != patched:
        raise ValueError('Edit mismatch')
    (output/'candidate.patch').write_bytes(patch.encode())
    with (target/'build.log').open('xb') as log:
        subprocess.run([str(BUILD),'policy'], cwd=target, stdout=log, stderr=subprocess.STDOUT,
                       check=True, timeout=120)
    objects = {p.name:stack.mix.digest(p) for p in target.glob('*.obj') if p.stem != 'w4_projection_test'}
    if not objects or any(stack.mix.digest(BUILD.parent/'tune'/n) != h for n,h in objects.items()):
        raise ValueError('Shared object mismatch')
    stack.mix.write_json(record, dict(parent=parent, choice=choice, original=SOURCE_SHA,
                         patched=sha256(patched.encode()).hexdigest(), runtime=stack.runtime(binary),
                         objects=objects, build_sha256=stack.mix.digest(BUILD)))
    return binary


def audit(output):
    parent, req = request()
    prev = read_json(evo.OUTPUT/'samples.json')['runtime']
    rank = read_json(output/'rank.json')
    choice = evo.validate(rank, req, prev)
    build_info = read_json(output/'build.json')
    data = read_json(output/'samples.json')
    _, _, patched, patch = edit(parent, choice)
    if (build_info['runtime'] != data['runtime'] or build_info['parent'] != parent or
            build_info['choice'] != choice or build_info['original'] != SOURCE_SHA or
            build_info['build_sha256'] != stack.mix.digest(BUILD) or
            build_info['patched'] != sha256(patched.encode()).hexdigest() or
            (output/'candidate.patch').read_bytes() != patch.encode() or
            any(prev[k] != data['runtime'][k] for k in prev if k != 'build') or
            any(prev['build'][k] != data['runtime']['build'][k] for k in ('infiniops.dll', 'infinirt.dll'))):
        raise ValueError('Build or proposal mismatch')
    result = evo.evaluate(output, [parent,'patched'], data)
    return dict(result, parent=parent, buffer=choice, parent_sha256=stack.mix.digest(evo.OUTPUT/'result.json'),
                patch_sha256=stack.mix.digest(output/'candidate.patch'), build_sha256=stack.mix.digest(output/'build.json'))


def run(exe, source, folder, output):
    parent, req = request()
    info = stack.runtime(exe)
    if info != read_json(evo.OUTPUT/'samples.json')['runtime']:
        raise ValueError('Expected the original r26 runner')
    if (output/'result.json').exists() or (output/'mismatch.json').exists():
        raise FileExistsError(output)
    output.mkdir(parents=True, exist_ok=True)
    stack.prepare(source, folder)
    tok = stack.Tokenizer.from_file(str(source/'tokenizer.json'))
    rank = output / 'rank.json'
    with stack.dense(source) as (w, extra):
        if not rank.exists():
            with stack.engine(exe, folder, tune=True) as proc:
                evo.propose((proc, w, extra, tok), req, rank, info)
        choice = evo.validate(read_json(rank), req, info)
        candidate = build(output, parent, choice)
        print('Built', parent, choice, flush=True)
        with stack.engine(candidate, folder, tune=True) as proc:
            evo.measure((proc, w, extra, tok), output, stack.runtime(candidate), [parent,'patched'], evo.reference())
    result = audit(output)
    stack.mix.write_json(output/'result.json', result)
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--exe', type=Path)
    p.add_argument('--source', type=Path, default=stack.MODEL)
    p.add_argument('--pack', type=Path, default=stack.PACK)
    p.add_argument('--output', type=Path, default=OUTPUT)
    args = p.parse_args()
    torch.set_num_threads(4)
    if args.exe:
        result = run(args.exe, args.source, args.pack, args.output)
    else:
        result = audit(args.output)
        if read_json(args.output/'result.json') != result:
            raise ValueError('Changed patch result')
    print(json.dumps(result, indent=2))
