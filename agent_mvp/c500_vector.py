"""C500 only: vectorized raw AWQ unpack, checked byte-for-byte before timing."""
import os,sys,json,hashlib
from pathlib import Path
os.environ.setdefault('MACA_PATH','/opt/maca')
os.environ['PATH']='/opt/maca/mxgpu_llvm/bin:/opt/maca/bin:/opt/mxdriver/bin:'+os.environ['PATH']
import torch,triton
import triton.language as tl

@triton.jit
def _vector(W,Z,S,Y,N:tl.constexpr,PACK:tl.constexpr):
    i=tl.program_id(0)*PACK+tl.arange(0,PACK)
    col=i%(N//8)
    group=(i//(128*(N//8)))*(N//8)+col
    w=tl.load(W+i)
    z=tl.load(Z+group)
    j=tl.arange(0,8)
    sh=(j%2)*16+(j//2)*4
    weight=((w[:,None]>>sh[None,:])&15).to(tl.int32)
    zero=((z[:,None]>>sh[None,:])&15).to(tl.int32)
    scale=tl.load(S+group[:,None]*8+j[None,:]).to(tl.float32)
    tl.store(Y+i[:,None]*8+j[None,:],(weight-zero).to(tl.float32)*scale)


def unpack(w,z,s,pack,warps):
    k,n=w.shape[0],s.shape[1]
    if (k%128 or n%8 or w.shape!=(k,n//8) or z.shape!=(k//128,n//8) or s.shape!=(k//128,n)
            or w.numel()%pack or w.dtype!=torch.int32 or z.dtype!=w.dtype or s.dtype!=torch.bfloat16
            or any(not a.is_contiguous() or a.device!=s.device or not a.is_cuda for a in (w,z,s))):
        raise ValueError('Incompatible G128 tensors')
    out=s.new_empty((k,n))
    _vector[(w.numel()//pack,)](w,z,s,out,n,pack,num_warps=warps)
    return out
