import json
import statistics
import sys
import time
from pathlib import Path

repo = Path(__file__).resolve().parent
sys.path.insert(0, str(repo))
import engine

mode = sys.argv[1]
if mode == "correctness":
    for n in (0, 1, 7, 1000):
        assert engine.compute(n) == n * (n - 1) // 2
    print(json.dumps({"ok": True}))
elif mode == "performance":
    samples = []
    for _ in range(5):
        start = time.perf_counter()
        engine.compute(5_000_000)
        samples.append(time.perf_counter() - start)
    median = statistics.median(samples)
    print(json.dumps({"score": 1 / median, "median_seconds": median, "samples": samples}))
else:
    raise SystemExit(f"unknown mode: {mode}")
