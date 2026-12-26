"""Compare MetaX providers with r30's Triton path; the default is CPU-only."""
import argparse
import ctypes
import json
import os
from pathlib import Path

from infinilm_patch.metax_provider import metax_probe as probe

PROJECTIONS = ('linear_attn.in_proj_q', 'linear_attn.in_proj_v', 'linear_attn.out_proj',
               'mlp.gate_proj', 'mlp.down_proj')
AUDIT_SHA = '2e5adb6fd5bdc5ef3d170fc0e7081d4ecbff7fd5dc0d7d44dfe6ac1e5bafb078'


def preflight(build, mixed, audit):
    lib = build / 'metax_provider.so'
    meta = json.loads((build / 'build.json').read_bytes())
    if (probe.sha(lib) != meta['library_sha256'] or probe.sha(build/'provider.maca') != meta['source_sha256']
            or meta['source_sha256'] != probe.sha(probe.ROOT/'provider.maca')
            or [r['returncode'] for r in meta['commands']] != [0, 0, 0, 0]):
        raise ValueError('Unverified native build')
    if probe.sha(audit) != AUDIT_SHA:
        raise ValueError('Unexpected CT reference')
    refs = {p['name']: p['dense_bf16_sha256'] for r in json.loads(audit.read_bytes())['success'] for p in r['parts']}
    index = json.loads((mixed/'model.safetensors.index.json').read_bytes())['weight_map']
    targets = {}
    for label in PROJECTIONS:
        prefix = 'model.language_model.layers.1.' + label
        names = {index[prefix + '.' + key] for key in ('qweight', 'qzeros', 'scales')}
        if prefix not in refs or names != {'model-00003.safetensors'}:
            raise ValueError('Missing projection ' + prefix)
        targets[prefix] = mixed / names.pop()
        if not targets[prefix].is_file():
            raise FileNotFoundError(targets[prefix])
    symbols = {s.split()[-1] for s in meta['symbols'].splitlines() if s.strip()}
    if not {'project_awq', 'project_awq_dynamic', 'project_awq_words'} <= symbols:
        raise ValueError('Missing provider')
    print('PREFLIGHT', meta['library_sha256'], len(targets), 'projections', flush=True)
    return meta, lib, refs, targets


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('build', type=Path)
    parser.add_argument('mixed', type=Path)
    parser.add_argument('audit', type=Path)
    parser.add_argument('--build-from', type=Path, metavar='SDK',
                        help='Compile into a new build directory from SDK/InfiniRT and SDK/InfiniOps')
    parser.add_argument('--run', action='store_true', help='Require one C500 and run the paired measurements')
    args = parser.parse_args()
    if args.build_from:
        import torch
        probe.build_only(args.build, args.build_from, int(torch._C._GLIBCXX_USE_CXX11_ABI))
    meta, lib, refs, targets = preflight(args.build, args.mixed, args.audit)
    if not args.run:
        print('CPU only: no tensor loading or device calls')
        return
    os.environ.setdefault('MACA_PATH', '/opt/maca')
    import torch
    if torch.cuda.device_count() != 1 or 'C500' not in torch.cuda.get_device_name():
        raise RuntimeError('Requires a single MetaX C500')
    if int(torch._C._GLIBCXX_USE_CXX11_ABI) != meta['abi']:
        raise RuntimeError('Provider ABI mismatch')
    handle = ctypes.CDLL(str(lib.resolve()))
    with Path('trials.jsonl').open('x', encoding='utf8') as out, torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
        for prefix, shard in targets.items():
            for words in (False, True):
                report = dict(library_sha256=meta['library_sha256'], device=torch.cuda.get_device_name(),
                              source_sha256=meta['source_sha256'], official_edge_verified=False)
                probe._benchmark(shard, probe.bind(handle, words), report, torch, prefix, vector=True, controls=refs)
                print(json.dumps(report, allow_nan=False), file=out, flush=True)
                print(prefix, report['provider'], report['winner'], flush=True)


if __name__ == '__main__':
    main()
