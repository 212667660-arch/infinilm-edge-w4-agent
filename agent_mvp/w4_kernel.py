"""One byte contains the even column in its low nibble and the odd column above it."""
import torch


def dequantize(packed, scale, zero):
    q = torch.stack((packed & 15, packed >> 4), dim=-1)
    q = q.reshape(*scale.shape, -1).to(torch.float32)
    weight = (q - zero[..., None]) * scale[..., None]
    return weight.flatten(1).bfloat16()


def linear(x, packed, scale, zero):
    return x @ dequantize(packed, scale, zero).T
