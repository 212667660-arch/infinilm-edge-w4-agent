"""Check the InfiniLM MetaX binding against the same inputs as Triton."""
import argparse
import ctypes
import json
import subprocess
from pathlib import Path

from c500_native_compare import AUDIT_SHA, PROJECTIONS
from infinilm_patch.metax_provider.build_bridge import ROOT, bind, sha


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
    args = parser.parse_args()
    layout(args.mixed, args.audit)
