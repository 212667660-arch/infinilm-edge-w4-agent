"""Check the InfiniLM MetaX binding against the same inputs as Triton."""
import argparse
import ctypes
import json
import subprocess
from pathlib import Path

from c500_native_compare import AUDIT_SHA, PROJECTIONS
from infinilm_patch.metax_provider.build_bridge import ROOT, bind, sha

BRIDGE_PROJECTIONS = (*PROJECTIONS, 'linear_attn.in_proj_qkv')
ROWS = (1, 16, 128)


def layout(mixed, audit, check_bytes=False):
    from safetensors import safe_open
    from hashlib import sha256
    if sha(audit) != AUDIT_SHA:
        raise ValueError('Unexpected CT audit')
    rows = json.loads(audit.read_bytes())['success']
    index = json.loads((mixed/'model.safetensors.index.json').read_bytes())['weight_map']
    shards = {f'model-{i:05d}.safetensors' for i in range(1, 68)}
    if len(index) != 1827 or set(index.values()) != shards:
        raise ValueError('Unexpected shard index')
    fields = {}
    for row in rows:
        n, k = row['ct_shape']
        if k % 128 or n % 64 or row['group_size'] != 128:
            raise ValueError(row['prefix'])
        for part in row['parts']:
            for key, shape in part['raw_shapes'].items():
                fields[part['name']+'.'+key] = (shape, 'BF16' if key == 'scales' else 'I32', part['raw_sha256'][key])
    if len(rows) != 346 or len(fields) != 1320 or not fields.keys() <= index.keys():
        raise ValueError('Incomplete AWQ layout')
    total = 0
    for name in sorted(shards):
        with safe_open(str(mixed/name), framework='pt', device='cpu') as f:
            if set(f.keys()) != {key for key in index if index[key] == name}:
                raise ValueError('Unexpected keys in '+name)
            for key in f.keys():
                tensor = f.get_slice(key)
                if key in fields:
                    if (tensor.get_shape(), tensor.get_dtype()) != fields[key][:2]:
                        raise ValueError('Unexpected weight metadata: '+key)
                    if check_bytes:
                        import torch
                        raw = f.get_tensor(key).view(torch.uint8).numpy()
                        if sha256(raw).hexdigest() != fields[key][2]:
                            raise ValueError('Changed AWQ field: '+key)
                        total += raw.nbytes
                        del raw
                elif tensor.get_dtype() != 'BF16':
                    raise ValueError('Unexpected dense dtype: '+key)
    print('HEADERS: 67 shards, 346 modules, 1320 AWQ fields, 507 BF16 fields')
    if check_bytes:
        if total != 11829637120:
            raise ValueError('Unexpected AWQ byte count')
        print('AWQ: 1320 digests verified,', total, 'bytes')
    return rows, index


def _parts(name):
    return [name[:-3] + c for c in 'qkv'] if name.endswith('in_proj_qkv') else [name]


def _projection(mixed, index, label):
    from awq_layout import decode_raw_awq
    from safetensors import safe_open
    import torch

    name = 'model.language_model.layers.1.' + label
    prefixes = _parts(name)
    shards = {index[prefix + '.' + field] for prefix in prefixes for field in
              ('qweight', 'qzeros', 'scales')}
    if len(shards) != 1:
        raise ValueError('Projection fields span multiple shards')
    with safe_open(str(mixed / next(iter(shards))), framework='pt', device='cpu') as shard:
        tensors = []
        for prefix in prefixes:
            fields = tuple(shard.get_tensor(prefix + '.' + field)
                           for field in ('qweight', 'qzeros', 'scales'))
            w, z, s = fields
            if (any(t.ndim != 2 or not t.is_contiguous() for t in fields)
                    or w.dtype != torch.int32 or z.dtype != torch.int32 or s.dtype != torch.bfloat16
                    or not w.numel() or w.shape[0] != 128 * s.shape[0] or s.shape[1] % 64
                    or s.shape[1] != w.shape[1] * 8 or z.shape != (s.shape[0], w.shape[1])):
                raise ValueError('Expected contiguous BF16 G128 AWQ fields: ' + prefix)
            tensors.append(fields)
    packed = tensors[0] if len(tensors) == 1 else tuple(torch.cat(parts, 1) for parts in zip(*tensors))
    return name, packed, decode_raw_awq(*packed)


def check_outputs(actual, baseline, expected):
    import torch

    if (actual.dtype != torch.bfloat16 or baseline.dtype != torch.bfloat16
            or expected.dtype != torch.float32 or actual.shape != baseline.shape
            or actual.shape != expected.shape or expected.ndim != 2
            or not all(torch.isfinite(t).all() for t in (actual, baseline, expected))):
        raise ValueError('Invalid bridge, Triton or reference output')
    norms = expected.norm(dim=1)
    if (norms == 0).any():
        raise ValueError('Zero FP32 reference row')
    diff = actual.contiguous().view(torch.uint8) != baseline.contiguous().view(torch.uint8)
    check = dict(output_bf16_sha256=sha_bytes(actual), baseline_bf16_sha256=sha_bytes(baseline),
                 differing_bytes=int(diff.sum()), differing_elements=int(diff.reshape(-1, 2).any(1).sum()),
                 exact_bf16=not bool(diff.any()))
    check['passed'] = check['exact_bf16']
    for prefix, output in (('', actual), ('baseline_', baseline)):
        error = output.float() - expected
        batch = check[prefix + 'relative_l2'] = float(error.norm() / expected.norm())
        worst = check[prefix + 'worst_row_relative_l2'] = float((error.norm(dim=1) / norms).max())
        check['passed'] &= batch < 0.01 and worst < 0.01
    return check


def run_projection(mixed, index, fn, label, refs, seed=42):
    import torch
    from c500_vector import unpack

    if torch.cuda.device_count() != 1 or 'C500' not in torch.cuda.get_device_name():
        raise RuntimeError('Requires one C500')
    prefix, (w, z, s), ref = _projection(mixed, index, label)
    device = torch.device('cuda:0')
    w, z, s = (tensor.contiguous().to(device) for tensor in (w, z, s))
    k, n = map(int, ref.shape)
    decoded = unpack(w, z, s, 512, 4)
    decoded_hash = sha_bytes(decoded.cpu())
    if decoded_hash != sha_bytes(ref.bfloat16()):
        raise ValueError('Triton decoding differs from FP32 reference rounded to BF16')
    parts = _parts(prefix)
    widths = [refs[p]['shape'][1] for p in parts]
    for part, block in zip(parts, ref.split(widths, dim=1)):
        if sha_bytes(block.bfloat16()) != refs[part]['dense_bf16_sha256']:
            raise ValueError('Decoded weight differs from CT audit: ' + part)
    generator = torch.Generator(device='cpu').manual_seed(seed)
    report = dict(projection=prefix, shape=[k, n], rows=list(ROWS), seed=seed,
                  device=torch.cuda.get_device_name(), baseline='triton_vector_512_w4',
                  decoded_bf16_sha256=decoded_hash, checks={},
                  official_edge_verified=False)
    error = ctypes.create_string_buffer(1024)
    for rows in ROWS:
        x_cpu = torch.randn((rows, k), generator=generator).bfloat16()
        expected = x_cpu.float() @ ref
        x = x_cpu.to(device).contiguous()
        y = torch.empty((rows, n), dtype=torch.bfloat16, device=device)
        # unpack already validates G128, packed shapes, dtypes and a shared CUDA device.
        if (w.device != device or x.device != device or y.device != device
                or x.shape != (rows, k) or y.shape != (rows, n)
                or x.dtype != torch.bfloat16 or y.dtype != x.dtype
                or not x.is_contiguous() or not y.is_contiguous()):
            raise ValueError('Invalid W4Execution buffers')
        baseline = (x @ decoded).cpu()
        torch.cuda.synchronize()
        status = fn(x.data_ptr(), w.data_ptr(), z.data_ptr(), s.data_ptr(), y.data_ptr(),
                    rows, k, n, error, len(error))
        torch.cuda.synchronize()
        if status:
            raise RuntimeError(error.value.decode(errors='replace'))
        check = report['checks'][str(rows)] = check_outputs(y.cpu(), baseline, expected)
        check['input_bf16_sha256'] = sha_bytes(x_cpu)
        print(prefix, 'M=', rows, 'different bytes:', check['differing_bytes'],
              'worst row L2:', check['worst_row_relative_l2'], flush=True)
    report['passed'] = all(check['passed'] for check in report['checks'].values())
    return report


def sha_bytes(tensor):
    import hashlib
    import torch
    return hashlib.sha256(tensor.contiguous().view(torch.uint8).numpy()).hexdigest()


def preflight(smoke, bridge):
    record = json.loads((bridge/'result.json').read_bytes())
    base = json.loads((smoke/'result.json').read_bytes())
    if (record['stage'] != 'bridge_link_only' or record['device_run'] is not False
            or record['smoke'] != base or base['stage'] != 'link_only' or base['device_run'] is not False
            or record['source'] != sha(ROOT/'w4_bridge.cpp') or record['library'] != sha(bridge/'w4_bridge.so')
            or base['patch'] != sha(ROOT.parent/'metax_awq.patch') or base['provider'] != sha(ROOT/'provider.maca')
            or base['smoke'] != sha(ROOT/'w4_smoke.cpp') or base['executable'] != sha(smoke/'w4_smoke')):
        raise ValueError('Unexpected bridge or smoke build')
    fn = bind(bridge/'w4_bridge.so')
    err = ctypes.create_string_buffer(256)
    if fn(*([None]*5), 1, 128, 64, err, len(err)) != 1 or b'Expected BF16' not in err.value:
        raise RuntimeError('Invalid buffers accepted')
    print('BRIDGE:', record['library'], 'loaded')
    return fn, record


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('mixed', type=Path)
    parser.add_argument('audit', type=Path)
    parser.add_argument('--smoke', type=Path, help='Verified w4_smoke build directory')
    parser.add_argument('--bridge', type=Path, help='Verified w4_bridge build directory')
    parser.add_argument('--check-bytes', action='store_true',
                        help='Read and verify all audited AWQ bytes')
    parser.add_argument('--projection', choices=(*BRIDGE_PROJECTIONS, 'all'),
                        help='Projection label for --run; QKV concatenates Q, K and V')
    parser.add_argument('--run', action='store_true',
                        help='Run synthetic smoke checks then the requested projections on one C500')
    parser.add_argument('--output', type=Path, help='New JSON file for --run results')
    args = parser.parse_args()
    if bool(args.smoke) != bool(args.bridge):
        parser.error('--smoke and --bridge must be provided together')
    if args.run and not args.projection:
        parser.error('--run requires --projection')
    if args.projection and not args.run:
        parser.error('--projection requires --run')
    if args.run and not args.smoke:
        parser.error('--run requires --smoke and --bridge')
    if args.output and (not args.run or args.output.exists() or not args.output.parent.is_dir()):
        parser.error('--output requires --run and a new file in an existing directory')
    audit, index = layout(args.mixed, args.audit, args.check_bytes)
    if not args.smoke:
        print('CPU_ONLY: layout checked; no bridge or device calls')
        raise SystemExit(0)
    fn, record = preflight(args.smoke, args.bridge)
    print('PREFLIGHT: bridge', record['library'], 'smoke', record['smoke']['executable'], flush=True)
    if not args.run:
        print('CPU_ONLY: preflight checked; no device execution')
        raise SystemExit(0)

    import torch
    if int(torch._C._GLIBCXX_USE_CXX11_ABI) != record['smoke']['abi']:
        raise RuntimeError('Bridge ABI mismatch')
    smoke = subprocess.check_output([args.smoke/'w4_smoke', '--run'], text=True, timeout=90)
    print(smoke, end='', flush=True)
    if smoke.splitlines() != [f'PASS W4Execution M={m} K=256 N=64' for m in ROWS]:
        raise RuntimeError('Incomplete W4Execution smoke checks')
    labels = BRIDGE_PROJECTIONS if args.projection == 'all' else [args.projection]
    refs = {p['name']: p for row in audit for p in row['parts']}
    with torch.inference_mode():
        checks = [run_projection(args.mixed, index, fn, label, refs) for label in labels]
    result = dict(stage='bridge_correctness', device_run=True, official_edge_verified=False,
                  smoke=smoke.splitlines(), executable=record['smoke']['executable'],
                  library=record['library'], audit=AUDIT_SHA, source=sha(Path(__file__)),
                  projections=checks, passed=all(p['passed'] for p in checks))
    text = json.dumps(result, indent=2, allow_nan=False)
    if args.output:
        with args.output.open('x', encoding='utf-8') as out:
            out.write(text)
        print('RESULT', args.output.name, sha(args.output), 'passed:', result['passed'])
    else:
        print(text)
    if not result['passed']:
        raise SystemExit(1)
