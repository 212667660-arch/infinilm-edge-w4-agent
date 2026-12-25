"""Build and score audited Qwen3.8 projections for the InfiniLM W4 probe."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

import torch
from safetensors import safe_open

from awq_layout import convert, decode_raw_awq
from mixed_awq import AUDIT, AUDIT_SHA, MS_REV
from qwen_w4 import unpack32

K, N, G = 5120, 2048, 128
ROWS = (1, 16, 128)
PREFIX = "model.language_model.layers.1.linear_attn.in_proj_qkv"
PROJECTION = PREFIX[:-3] + "q"
SAMPLE = Path(__file__).resolve().parents[1] / "_review_build/ms-687c9f99/mixed_sample.safetensors"
INPUT, REFERENCE = "fixture.bin", "reference.f32"
LIMIT = 0.01  # Internal relative L2 threshold, not an official contest rule.
ORDER = ["qweight:i32", "qzeros:i32", "scales:bf16", "input:bf16"]


def raw(tensor):
    return tensor.contiguous().view(torch.uint8).numpy().tobytes()


def audited_part(projection):
    audit = AUDIT.read_bytes()
    if sha256(audit).hexdigest() != AUDIT_SHA:
        raise ValueError("Layout audit revision mismatch")
    (prefix, part), = [(r["prefix"], p) for r in json.loads(audit)["success"]
                       for p in r["parts"] if p["name"] == projection]
    a, b = part["range"]
    if b - a != part["shape"][1] or a % 8 or b % 8 or part["exact"] is not True:
        raise ValueError("Invalid projection slice in layout audit")
    return prefix, part


def inputs(k, seed):
    if type(seed) is not int:
        raise ValueError("Invalid input seed")
    x = torch.randn((max(ROWS), k), generator=torch.Generator().manual_seed(seed)).bfloat16()
    x[1:4].zero_()
    x[1, 0] = x[2, G] = x[3, k - 1] = 1
    return x


def make(folder, source, projection=PROJECTION, seed=46):
    prefix, part = audited_part(projection)
    a, b = part["range"]
    k, n = part["shape"]
    with safe_open(str(source), framework="pt", device="cpu") as file:
        ct = {f: file.get_tensor(f"{prefix}.{f}")
              for f in ("weight_shape", "weight_packed", "weight_zero_point", "weight_scale")}
        awq = convert(ct, prefix)
    fields = ("qweight", "qzeros", "scales")
    w, z, s = (awq[projection + "." + f] for f in fields)
    for name, t in zip(fields, (w, z, s)):
        if list(t.shape) != part["raw_shapes"][name] or sha256(raw(t)).hexdigest() != part["raw_sha256"][name]:
            raise ValueError(f"AWQ audit mismatch: {name}")

    q_ct = unpack32(ct["weight_packed"][a:b]).reshape(n, k // G, G)
    z_ct = unpack32(ct["weight_zero_point"][a // 8:b // 8].T).T.contiguous()
    dense = ((q_ct.float() - z_ct[:, :, None]) * ct["weight_scale"][a:b, :, None]).reshape(n, k).T.contiguous()
    if not torch.equal(dense, decode_raw_awq(w, z, s)) or sha256(raw(dense.bfloat16())).hexdigest() != part["dense_bf16_sha256"]:
        raise ValueError("Independent CT and AWQ decodes differ")
    x = inputs(k, seed)
    ref = torch.cat([x[:m].float() @ dense for m in ROWS])
    fixture, reference = b"".join(map(raw, (w, z, s, x))), raw(ref)
    folder.mkdir(parents=True)
    (folder / INPUT).write_bytes(fixture)
    (folder / REFERENCE).write_bytes(reference)
    info = dict(model_revision=MS_REV, projection=projection, k=k, n=n, group_size=G, rows=ROWS, seed=seed,
                fixture_order=ORDER,
                audit_sha256=AUDIT_SHA, awq_tensor_sha256=part["raw_sha256"],
                dense_bf16_sha256=part["dense_bf16_sha256"], relative_l2_limit=LIMIT,
                sha256={INPUT: sha256(fixture).hexdigest(), REFERENCE: sha256(reference).hexdigest()})
    (folder / "manifest.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    return info


def checked_fixture(folder, projection):
    info = json.loads((folder / "manifest.json").read_bytes())
    _, part = audited_part(projection)
    k, n = part["shape"]
    if (info["model_revision"], info["projection"], info["k"], info["n"], info["group_size"],
        tuple(info["rows"]), info["audit_sha256"], info["awq_tensor_sha256"],
        info["dense_bf16_sha256"], info["fixture_order"], info["relative_l2_limit"]) != (
            MS_REV, projection, k, n, G, ROWS, AUDIT_SHA, part["raw_sha256"],
            part["dense_bf16_sha256"], ORDER, LIMIT):
        raise ValueError("Unexpected fixture metadata")
    fixture, reference = ((folder / f).read_bytes() for f in (INPUT, REFERENCE))
    for name, data in ((INPUT, fixture), (REFERENCE, reference)):
        if sha256(data).hexdigest() != info["sha256"][name]:
            raise ValueError(f"File hash mismatch: {name}")
    offset = 0
    for field, size in (("qweight", k*n//2), ("qzeros", k//G*n//2), ("scales", k//G*n*2)):
        if sha256(memoryview(fixture)[offset:offset+size]).hexdigest() != part["raw_sha256"][field]:
            raise ValueError(f"Wrong projection data: {field}")
        offset += size
    if fixture[offset:] != raw(inputs(k, info["seed"])):
        raise ValueError("Input does not match seed")
    return info, fixture, reference


def check(folder, actual, projection=PROJECTION):
    info, _, reference = checked_fixture(folder, projection)
    return score(actual.read_bytes(), reference, info["n"], projection)


def score(data, reference, n, projection):
    count = sum(ROWS) * n
    if len(reference) != 4 * count or len(data) != 2 * count:
        raise ValueError("Incorrect native output or reference file size")
    expected = torch.frombuffer(bytearray(reference), dtype=torch.float32).reshape(-1, n)
    observed = torch.frombuffer(bytearray(data), dtype=torch.bfloat16).reshape(-1, n).float()
    if not torch.isfinite(expected).all() or (torch.linalg.vector_norm(expected, dim=1) == 0).any():
        raise ValueError("Invalid FP32 reference")
    rows = []
    for m, a, b in zip(ROWS, observed.split(ROWS), expected.split(ROWS)):
        if not torch.isfinite(a).all():
            raise ValueError(f"Nonfinite output at M={m}")
        error = a - b
        rel = float(torch.linalg.vector_norm(error) / torch.linalg.vector_norm(b))
        # A failed one-hot boundary row barely affects the norm of a random batch.
        per_row = torch.linalg.vector_norm(error, dim=1) / torch.linalg.vector_norm(b, dim=1)
        worst = float(per_row.max())
        rows.append(dict(m=m, relative_l2=rel, worst_row_relative_l2=worst,
                         worst_row=int(per_row.argmax()), max_abs=float(error.abs().max()),
                         passed=rel <= LIMIT and worst <= LIMIT))
    return dict(projection=projection, relative_l2_limit=LIMIT, result_sha256=sha256(data).hexdigest(),
                results=rows, all_passed=all(x["passed"] for x in rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    new = sub.add_parser("make")
    new.add_argument("folder", type=Path)
    new.add_argument("--source", type=Path, default=SAMPLE)
    new.add_argument("--projection", default=PROJECTION)
    new.add_argument("--seed", type=int, default=46)
    inspect = sub.add_parser("check")
    inspect.add_argument("folder", type=Path)
    inspect.add_argument("actual", type=Path)
    inspect.add_argument("--projection", default=PROJECTION)
    args = p.parse_args()
    torch.set_num_threads(2)
    if sys.byteorder != "little":
        p.error("The probe writes little-endian files")
    result = (make(args.folder, args.source, args.projection, args.seed) if args.action == "make"
              else check(args.folder, args.actual, args.projection))
    print(json.dumps(result, indent=2, allow_nan=False))
    if not result.get("all_passed", True):
        sys.exit(1)
