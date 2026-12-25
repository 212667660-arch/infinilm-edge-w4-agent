"""Decode asymmetric compressed-tensors W4 G128 directly to row-major BF16 [N,K]."""
import hashlib

import torch
import triton
import triton.language as tl


@triton.jit
def _decode(W, Z, S, Y, K: tl.constexpr):
    i = tl.program_id(0) * 1024 + tl.arange(0, 1024)
    n = i // K
    group = (n // 8) * (K // 128) + (i % K) // 128
    # W packs K, Z packs N. The common unsigned offset cancels in q - z.
    q = (tl.load(W + i // 8) >> ((i % 8) * 4)) & 15
    z = (tl.load(Z + group) >> ((n % 8) * 4)) & 15
    scale = tl.load(S + i // 128).to(tl.float32)
    tl.store(Y + i, (q - z).to(tl.float32) * scale)


def decode(w, z, s):
    """Inputs are contiguous CUDA tensors [N,K/8], [N/8,K/128], [N,K/128]."""
    if not all(isinstance(t, torch.Tensor) and t.ndim == 2 for t in (w, z, s)):
        raise ValueError("Expected three matrices")
    if (w.dtype, z.dtype, s.dtype) != (torch.int32, torch.int32, torch.bfloat16):
        raise TypeError("Expected int32 packed weights, int32 zero points and BF16 scales")
    n, k = w.size(0), w.size(1) * 8
    if (not n or not k or n % 8 or k % 128 or n * k > 2**31
            or z.shape != (n // 8, k // 128) or s.shape != (n, k // 128)):
        raise ValueError("Invalid compressed-tensors W4 G128 dimensions")
    if not w.is_cuda or not all(t.device == w.device and t.is_contiguous() for t in (w, z, s)):
        raise ValueError("Expected contiguous tensors on the same CUDA device")
    # N % 8 == K % 128 == 0 makes every 1024-element block complete.
    with torch.cuda.device(w.device):
        y = s.new_empty((n, k))
        _decode[(n * k // 1024,)](w, z, s, y, k)
    return y


def _digest(*tensors):
    h = hashlib.sha256()
    for t in tensors:
        h.update(t.contiguous().view(torch.uint8).numpy())
    return h.hexdigest()


def _read_k_projection(path):
    from safetensors import safe_open

    prefix = "model.language_model.layers.3.self_attn.k_proj."
    with safe_open(str(path), framework="pt", device="cpu") as f:
        keys = set(f.keys())
        if prefix + "qweight" not in keys:
            base = "" if "weight_packed" in keys else prefix
            return tuple(f.get_tensor(base + name) for name in
                         ("weight_packed", "weight_zero_point", "weight_scale"))
        w, z, s = (f.get_tensor(prefix + field) for field in ("qweight", "qzeros", "scales"))

    # Undo only the sample's earlier AWQ conversion. This never runs during inference.
    def unpack(t):
        shifts = torch.tensor([0, 16, 4, 20, 8, 24, 12, 28], dtype=torch.int32)
        return ((t[..., None] >> shifts) & 15).flatten(1)

    def pack(t):
        shifts = torch.arange(0, 32, 4, dtype=torch.int32)
        return (t.reshape(t.size(0), -1, 8) << shifts).sum(-1, dtype=torch.int32)

    return pack(unpack(w).T), pack(unpack(z)).T.contiguous(), s.T.contiguous()


@torch.inference_mode()
def run_check(awq_file):
    """Check one real K projection, then tile it to exercise every remaining model shape."""
    w, z, s = _read_k_projection(awq_file)
    raw_hash = _digest(w, z, s)
    # Digests from the original CT sample and its independent CPU BF16 reference [K,N].
    if raw_hash != "328668b59fcc939849e897e11d44688b53db4287e9e7b586e391f723d05233a5":
        raise ValueError("Packed data differs from the original layer-3 CT K projection")
    w, z, s = w.cuda(), z.cuda(), s.cuda()
    actual = decode(w, z, s)
    result_hash = _digest(actual.T.cpu())
    if result_hash != "b2d85941bcb0743916debd3ede692d9fb9e84cc4c720821b88af559f7d403bc7":
        raise ValueError("GPU K projection differs from the CPU BF16 reference")

    def check_shape(n, k):
        def tile(t, width):
            return t.repeat(n // 1024, (k + 5119) // 5120)[:, :width].contiguous()

        y = decode(tile(w, k // 8), tile(z, k // 128), tile(s, k // 128))
        if not torch.equal(y, tile(actual, k)):
            raise ValueError(f"Tiled CT decode mismatch for [{n}, {k}]")

    tiled = [(6144, 5120), (10240, 5120), (12288, 5120), (17408, 5120),
             (5120, 6144), (5120, 17408)]
    for n, k in tiled:
        check_shape(n, k)
    result = dict(device=torch.cuda.get_device_name(), triton=triton.__version__,
                  ct_sha256=raw_hash, bf16_kn_sha256=result_hash, exact=True,
                  real_shape=list(actual.shape), tiled_shapes=tiled)
    print("CT_RESULT", result, flush=True)
    return result


if __name__ == "__main__":
    import sys
    run_check(sys.argv[1])
