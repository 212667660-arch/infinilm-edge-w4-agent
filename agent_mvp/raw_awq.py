"""Load and validate one raw InfiniLM AWQ projection on CPU."""

import torch
from safetensors.torch import load_file


SHIFTS = torch.tensor([0, 16, 4, 20, 8, 24, 12, 28], dtype=torch.int32)


def load_raw_awq_projection(path, projection=None):
    data = load_file(str(path))
    candidates = sorted(key[:-len(".qweight")] for key in data if key.endswith(".qweight"))
    if projection is None:
        if len(candidates) != 1:
            raise ValueError(f"Specify one projection from: {candidates}")
        prefix = candidates[0]
    else:
        matches = [name for name in candidates if name == projection or name.endswith("." + projection)]
        if len(matches) != 1:
            raise ValueError(f"Projection must uniquely match one of: {candidates}")
        prefix = matches[0]

    w, z, s = (data[prefix + "." + name] for name in ("qweight", "qzeros", "scales"))
    if w.ndim != 2 or z.ndim != 2 or s.ndim != 2:
        raise ValueError(f"Unexpected raw AWQ tensor rank for {prefix}")
    k, packed_n = w.shape
    n = packed_n * 8
    groups = s.size(0)
    if (not k or not n or not groups or k % groups
            or z.shape != (groups, packed_n) or s.shape != (groups, n)
            or w.dtype != torch.int32 or z.dtype != torch.int32
            or s.dtype not in (torch.float16, torch.bfloat16)
            or not all(t.device.type == "cpu" and t.is_contiguous() for t in (w, z, s))
            or not torch.isfinite(s).all() or (s <= 0).any()):
        raise ValueError(f"Unexpected raw AWQ layout for {prefix}")

    q = ((w.unsqueeze(-1) >> SHIFTS) & 15).flatten(1)
    zeros = ((z.unsqueeze(-1) >> SHIFTS) & 15).flatten(1)
    group_size = k // groups
    ref = ((q.reshape(groups, group_size, n) - zeros[:, None]).float()
           * s.float()[:, None]).reshape(k, n)
    return prefix, (w, z, s), ref
