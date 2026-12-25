"""Check all text metadata and a real mixed checkpoint subset through the pinned Torch loader."""
import json
from pathlib import Path
import tempfile

from verify import LOADER, PIN, REPO, compare, git, loader, torch
import mixed_awq as mix

META = mix.PLAN.parent
OUT = mix.HERE / "artifacts/mixed_awq"
SAMPLE_SHA = "7ac1012e122fc6115e4cf9a1ee6ed213866dbaab8de2c8a1b5b71ba046933859"


def negative_checks(rows, cfg):
    index = json.loads((META / mix.INDEX).read_bytes())["weight_map"]
    qkv = mix.LAYERS + "1.linear_attn.in_proj_qkv.weight"
    missing = index.copy()
    del missing[qkv + "_zero_point"]
    invalid = [
        ("missing_zero_point", lambda: mix.routes(cfg, missing, rows)),
        ("parent_ignore", lambda: mix.routes(cfg, index, [
            dict(r, route="BF16") if r["source"] == qkv else r for r in rows])),
        ("duplicate_target", lambda: mix.routes(cfg, index, [
            dict(rows[0], target_keys=rows[1]["target_keys"]), *rows[1:]])),
        ("wrong_dense_shape", lambda: mix.project(rows[0], lambda _: torch.zeros(1).bfloat16())),
        ("wrong_ct_shape", lambda: mix.project(next(r for r in rows if r["source"] == qkv),
                                                lambda _: torch.tensor([5120, 10240]))),
    ]
    for label, call in invalid:
        try:
            call()
        except ValueError:
            continue
        raise AssertionError(f"Invalid input accepted: {label}")
    return [label for label, _ in invalid]


def metadata(rows, cfg, remap):
    refs = mix.reference(mix.AUDIT)
    # W4 shapes come from the independent full C500 run. Dense shapes come from the headers.
    headers = {}
    for name in {r["shard"] for r in rows}:
        raw = (META / (name + ".header")).read_bytes()
        headers.update(json.loads(raw[8:]))
    data, norms = {}, set()
    for row in rows:
        key = row["source"]
        if row["route"] == "W4_G128":
            for target in row["target_keys"]:
                dtype = torch.bfloat16 if target.endswith(".scales") else torch.int32
                data[target] = torch.empty(refs[target][0], dtype=dtype, device="meta")
            continue
        spec = headers[key]
        assert spec["dtype"] == "BF16"
        if len(spec["shape"]) == 1:
            value = torch.zeros(spec["shape"], dtype=torch.bfloat16)
            if key.endswith("norm.weight") and not key.endswith("linear_attn.norm.weight"):
                norms.add(key)
        else:
            value = torch.empty(spec["shape"], dtype=torch.bfloat16, device="meta")
        data.update(mix.project(row, lambda _: value))
    actual = remap(data, cfg, defer_tie=True)
    assert len(actual) == 1827 and set(actual) == {k for r in rows for k in r["target_keys"]}
    assert len(norms) == 161
    for key, value in actual.items():
        if value.device.type == "cpu":
            assert (value == int(key in norms)).all(), key
    assert [actual[mix.LAYERS + f"0.linear_attn.in_proj_{p}.weight"].shape for p in "qkv"] == [
        (2048, 5120), (2048, 5120), (6144, 5120)]
    return len(actual), len(norms)


def run(tmp):
    cfg, rows = mix.prepare(META)
    assert "vision_config" not in cfg and not cfg["tie_word_embeddings"]
    upstream = tmp / "modeling_utils.py"
    upstream.write_bytes(git(REPO, "show", f"{PIN}:{LOADER}"))
    read, remap = loader(upstream)
    keys, offsets = metadata(rows, cfg, remap)
    sample = META / "mixed_sample.safetensors"
    assert mix.digest(sample) == SAMPLE_SHA
    source = read(str(sample))
    subset = [dict(r, shard=sample.name) for r in rows
              if r["source"] in source or r["source"] + "_packed" in source]
    refs = mix.reference(mix.AUDIT)
    matches, loaded = 0, {}
    for layer, batch in mix.batches(META, subset, check=True):
        path = tmp / f"layer-{layer}.safetensors"
        mix.write_shard(path, batch)
        checkpoint = read(str(path))
        compare(checkpoint, batch)
        mapped = remap(checkpoint, cfg, defer_tie=True)
        matches += mix.check_awq(mapped, refs)
        loaded.update(mapped)
    for name in ("0.input_layernorm", "1.linear_attn.norm", "3.self_attn.q_norm", "3.self_attn.k_proj"):
        key = mix.LAYERS + name + ".weight"
        expected = source[key] + 1 if name in ("0.input_layernorm", "3.self_attn.q_norm") else source[key]
        compare({key: loaded[key]}, {key: expected})
    assert (len(source), len(loaded), matches) == (8, 13, 9)
    errors = negative_checks(rows, json.loads((META / "config.json").read_bytes()))
    OUT.mkdir(parents=True, exist_ok=True)
    mix.write_json(OUT / "config.json", cfg)
    report = dict(scope="CPU, isolated InfiniLM Torch read and remap", upstream=PIN,
                  loader_sha256=mix.digest(upstream), revision=mix.MS_REV, sample_sha256=SAMPLE_SHA,
                  config_sha256=mix.digest(OUT / "config.json"), slots=len(rows),
                  metadata_keys=keys, offset_norms=offsets, real_source_fields=len(source),
                  real_loaded_keys=len(loaded), real_awq_hash_matches=matches, rejected=errors,
                  native_engine_loaded=False, edge_w4=False)
    mix.write_json(OUT / "loader.json", report)
    return report


if __name__ == "__main__":
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as root:
        print(json.dumps(run(Path(root)), indent=2))
