"""Resume the two pinned text shards on Windows; leave the C500 sources unchanged."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from hashlib import sha256
from itertools import islice
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / 'agent_mvp'))
from fetch_qwen38 import MS_FILES, MS_BASE, MS_REV, digest, read


def shard(path, size, expected, chunk=16 << 20):
    partial = path.with_suffix('.part')
    log = path.with_suffix('.offsets')
    done = set(map(int, log.read_text().split())) if log.exists() else set()
    offsets = set(range(0, size, chunk))
    if not partial.exists() and not done:
        with partial.open('xb') as out:
            out.truncate(size)
    if partial.stat().st_size != size or not done <= offsets:
        raise ValueError('Invalid partial file or offset log')

    def get(start):
        return read(path.name, min(chunk, size-start), start, MS_BASE, size)

    start_time = time.monotonic()
    with partial.open('r+b', buffering=0) as out, log.open('a', buffering=1) as records, ThreadPoolExecutor(5) as pool:
        pending = iter(sorted(offsets - done))
        jobs = {pool.submit(get, i): i for i in islice(pending, 5)}
        while jobs:
            job = next(as_completed(jobs))
            pos = jobs.pop(job)
            data = job.result()
            out.seek(pos)
            if out.write(data) != len(data):
                raise IOError('Short disk write')
            print(pos, file=records)
            done.add(pos)
            if len(done) % 32 == 0 or len(done) == len(offsets):
                print(path.name, len(done), '/', len(offsets), round(time.monotonic()-start_time, 1), flush=True)
            i = next(pending, None)
            if i is not None:
                jobs[pool.submit(get, i)] = i
    if digest(partial) != expected:
        raise ValueError('Shard checksum mismatch: ' + path.name)
    partial.rename(path)


if __name__ == '__main__':
    for name, (size, sha) in MS_FILES.items():
        path = HERE / name
        if not path.exists() and name.endswith('.safetensors'):
            shard(path, size, sha)
        else:
            if not path.exists():
                data = read(name, size, base=MS_BASE)
                if sha256(data).hexdigest() != sha:
                    raise ValueError(name)
                with path.open('xb') as f:
                    f.write(data)
            if path.stat().st_size != size or digest(path) != sha:
                raise ValueError(name)
        print('Verified', name, size, sha, flush=True)
    print('DONE', MS_REV, flush=True)
