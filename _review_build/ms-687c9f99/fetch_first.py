"""Fetch the pinned dense layer 0 and only the token embedding rows in the text regression."""
import json
import math
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor

import fetch_sample as src
from fetch_qwen38 import read, digest
from mixed_awq import PLAN, PLAN_SHA

PREFIX = src.LAYERS + '0.'
CPU = src.MVP / 'artifacts/c500_layer1_text_r13_20261225.zip'
TARGET = src.HERE / 'first_text.safetensors'


def fetch():
    if digest(PLAN) != PLAN_SHA or digest(CPU) != '7f751d84bc74e7300e6e979b14cb5a5c3994e3e252dc30962d66b20304f796c9':
        raise ValueError('Changed model plan or text archive')
    plan = json.loads(PLAN.read_bytes())
    header = src.HERE / (src.SHARD + '.header')
    if digest(header) != plan['hashes'][header.name]:
        raise ValueError('Wrong shard header')
    specs = json.loads(header.read_bytes()[8:])
    with zipfile.ZipFile(CPU) as z:
        ids = sorted({i for row in json.loads(z.read('result.json'))['inputs'].values() for i in row['ids']})
    if len(ids) != 64 or not 0 <= min(ids) <= max(ids) < 248320:
        raise ValueError('Invalid token set')
    for name in ('tokenizer.json', 'tokenizer_config.json'):
        path = src.HERE / name
        size, expected = src.MS_FILES[name]
        if not path.exists():
            buf = read(name, size, base=src.MS_BASE)
            if src.sha(buf) != expected:
                raise ValueError('Tokenizer hash mismatch')
            with path.open('xb') as f:
                f.write(buf)
        if digest(path) != expected:
            raise ValueError(name)
    if TARGET.exists():
        if digest(TARGET) != json.loads(TARGET.with_suffix('.json').read_bytes())['sha256']:
            raise ValueError('Existing layer changed')
        return
    fields = {}
    for row in plan['plan']:
        key = row['source']
        if not key.startswith(PREFIX):
            continue
        spec = specs[key]
        if row['shard'] != src.SHARD or row['shape'] != spec['shape'] or spec['dtype'] != 'BF16':
            raise ValueError(key)
        start, stop = [header.stat().st_size + x for x in spec['data_offsets']]
        fields[key] = (start, stop, spec['shape'])
    if len(fields) != 14:
        raise ValueError('Incomplete layer')
    emb = specs['model.language_model.embed_tokens.weight']
    if emb['shape'] != [248320, 5120] or emb['dtype'] != 'BF16':
        raise ValueError('Wrong embedding dimensions')
    for token in ids:
        start = header.stat().st_size + emb['data_offsets'][0] + token * 10240
        fields[f'token.{token}'] = (start, start + 10240, [5120])
    pieces = {}
    for key, (a, b, shape) in fields.items():
        if not 0 < a < b <= src.TOTAL or b - a != 2 * math.prod(shape):
            raise ValueError(key)
        pieces[key] = [(i, min(b, i + (6 << 20))) for i in range(a, b, 6 << 20)]

    def get(pair):
        for attempt in range(3):
            try:
                return src.read_chunk(*pair)[1]
            except (ValueError, IOError):
                if attempt == 2:
                    raise
                time.sleep(2 ** attempt)

    with ThreadPoolExecutor(max_workers=3) as pool:
        count = sum(pool.map(get, (p for chunks in pieces.values() for p in chunks)))
    state = {}
    for key, chunks in pieces.items():
        data = bytearray()
        for pair in chunks:
            data.extend(src.read_chunk(*pair)[0])
        state[key] = src.torch.frombuffer(data, dtype=src.torch.bfloat16).reshape(fields[key][2])
        if not src.torch.isfinite(state[key]).all():
            raise ValueError('Invalid BF16 tensor')
    sample = src.load_file(str(src.SAMPLE))
    if not src.torch.equal(state[PREFIX + 'input_layernorm.weight'], sample[PREFIX + 'input_layernorm.weight']):
        raise ValueError('Existing norm mismatch')
    tmp = TARGET.with_suffix('.tmp')
    src.save_file(state, str(tmp), metadata={'revision': src.MS_REV})
    report = dict(revision=src.MS_REV, ids=ids, fields=fields, sha256=digest(tmp), source=src.SHARD)
    TARGET.with_suffix('.json').write_text(json.dumps(report, indent=2), encoding='utf8')
    tmp.rename(TARGET)
    print('verified ranges', len(fields), 'downloaded', count, report['sha256'], flush=True)


if __name__ == '__main__':
    src.torch.set_num_threads(2)
    fetch()
