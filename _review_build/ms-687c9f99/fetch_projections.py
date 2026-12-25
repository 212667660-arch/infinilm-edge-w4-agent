"""Fetch only the missing W4 tensors needed by the local native projection tests."""
import json
import math
import time

import fetch_sample as src
from mixed_awq import AUDIT_SHA, CT, check_awq, reference


def main():
    src.torch.set_num_threads(2)
    header = (src.HERE / (src.SHARD + ".header")).read_bytes()
    src.require(src.sha(header) == "fe611673115385782f433d6dd8498e107dd3ee4929b604a6b8f827e52c4384d3",
                "Unexpected first shard header")
    specs = json.loads(header[8:])
    refs = reference(src.REPORT)
    for label in ("1.linear_attn.in_proj_z", "1.linear_attn.out_proj", "3.self_attn.o_proj",
                  "1.mlp.down_proj", "1.mlp.gate_proj", "1.mlp.up_proj"):
        prefix = src.LAYERS + label
        path = src.HERE / (label + ".safetensors")
        tensors = src.load_file(str(path)) if path.exists() else {}
        for suffix in CT:
            key = prefix + ".weight" + suffix
            if key in tensors:
                continue
            spec = specs[key]
            dtype = src.DTYPES[spec["dtype"]]
            a, b = [len(header) + i for i in spec["data_offsets"]]
            size = math.prod(spec["shape"]) * src.torch.empty((), dtype=dtype).element_size()
            src.require(len(header) <= a < b <= src.TOTAL and size == b - a <= 48 << 20, key)
            data = bytearray()
            for start in range(a, b, 6 << 20):
                for attempt in range(3):
                    try:
                        chunk, _ = src.read_chunk(start, min(start + (6 << 20), b))
                        break
                    except (IOError, ValueError):
                        if attempt == 2:
                            raise
                        time.sleep(2 ** attempt)
                data.extend(chunk)
            tensors[key] = src.torch.frombuffer(data, dtype=dtype).reshape(spec["shape"])
        ct = {k.split(".")[-1]: t for k, t in tensors.items()}
        src.require(check_awq(src.convert(ct, prefix), refs) == 3, label)
        if not path.exists():
            tmp = path.with_suffix(".tmp")
            src.save_file(tensors, str(tmp), metadata={"revision": src.MS_REV, "audit": AUDIT_SHA})
            tmp.rename(path)
        print(f"{label}: 3 AWQ hashes matched", flush=True)


if __name__ == "__main__":
    main()
