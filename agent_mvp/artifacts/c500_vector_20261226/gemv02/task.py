"""Single-token C500 AWQ G128 experiment. No expanded K x N weight in device memory."""
import os
os.environ.setdefault('MACA_PATH', '/opt/maca')
os.environ['PATH'] = '/opt/maca/mxgpu_llvm/bin:/opt/maca/bin:/opt/mxdriver/bin:' + os.environ['PATH']

import torch
import triton
import triton.language as tl


@triton.jit
def _group_dot(X, W, Z, S, Out, N: tl.constexpr, BN: tl.constexpr):
    g = tl.program_id(1)
    col = tl.program_id(0) * BN + tl.arange(0, BN)
    row = g * 128 + tl.arange(0, 128)
    shift = (col % 2) * 16 + ((col % 8) // 2) * 4
    zero = ((tl.load(Z + g * (N // 8) + col // 8) >> shift) & 15).to(tl.int32)
    scale = tl.load(S + g * N + col).to(tl.float32)
    packed = tl.load(W + row[:, None] * (N // 8) + col[None, :] // 8)
    val = ((packed >> shift[None, :]) & 15).to(tl.int32)
    w = ((val - zero[None, :]).to(tl.float32) * scale[None, :]).to(tl.bfloat16)
    x = tl.load(X + row).to(tl.float32)
    tl.store(Out + g * N + col, tl.sum(x[:, None] * w.to(tl.float32), axis=0))


def gemv(x, w, z, s, tile=64, warps=4):
    k, packed_n = w.shape
    n = packed_n * 8
    if (x.numel() != k or x.shape[-1] != k or k % 128 or tile not in (8, 16, 32, 64, 128) or n % tile
            or z.shape != (k//128, packed_n) or s.shape != (k//128, n)
            or any(t.device != x.device or not t.is_cuda or not t.is_contiguous() for t in (x,w,z,s))
            or x.dtype != torch.bfloat16 or s.dtype != x.dtype or w.dtype != torch.int32 or z.dtype != w.dtype):
        raise ValueError('Expected one contiguous BF16 row and compatible AWQ G128 tensors')
    partial = x.new_empty((k//128,n), dtype=torch.float32)
    _group_dot[(n//tile,k//128)](x,w,z,s,partial,n,tile,num_warps=warps)
    return partial.sum(0).bfloat16().reshape(*x.shape[:-1], n)
from pathlib import Path
import sys,json,hashlib
sys.path.insert(0,'/data/contest_work/c500_mixed_bundle_1223_r4/agent_mvp')
from c500_awq import fused
from w4_search import _judge, _time_us
from safetensors import safe_open

@torch.inference_mode()
def probe():
    if torch.cuda.device_count()!=1 or 'C500' not in torch.cuda.get_device_name():raise RuntimeError('Expected C500')
    base=Path('/data/contest_work/mixed_text_1222')
    report={'device':torch.cuda.get_device_name(),'triton':triton.__version__,'torch':str(torch.__version__),'rows':[]}
    for label in ['mlp.gate_proj','mlp.down_proj','linear_attn.in_proj_z','linear_attn.out_proj','linear_attn.in_proj_qkv']:
        pref='model.language_model.layers.1.'+label
        names=[pref] if not label.endswith('_qkv') else [pref[:-3]+c for c in 'qkv']
        with safe_open(str(base/'model-00003.safetensors'),framework='pt',device='cpu') as f:
            w,z,s=[torch.cat([f.get_tensor(n+'.'+field) for n in names],1).cuda() for field in ('qweight','qzeros','scales')]
        torch.manual_seed(127)
        x=torch.randn((1,w.shape[0]),device='cuda',dtype=torch.bfloat16)
        def before(x):return x @ fused(w,z,s,1024)
        y=before(x)
        for tile,warps in [(8,1),(8,2),(16,1),(16,2),(32,4),(32,8)]:
            def after(x):return gemv(x,w,z,s,tile,warps)
            a=after(x)
            err=float((a.float()-y.float()).norm()/y.float().norm())
            record=dict(label=label,tile=tile,warps=warps,k=w.size(0),n=s.size(1),l2=err,changes=int((a!=y).sum()),baseline_us={'1':[]},candidate_us={'1':[]})
            if not err < 0.01:raise ValueError(record)
            for key,fn in [('baseline',before),('candidate',after)]:
                torch.cuda.reset_peak_memory_stats()
                mem=torch.cuda.memory_allocated()
                _time_us(fn,(x,),8)
                record[key+'_peak']=torch.cuda.max_memory_allocated()-mem
            for i in range(9):
                for key,fn in [('baseline',before),('candidate',after)][::1 if i%2==0 else -1]:
                    record[key+'_us']['1'].append(_time_us(fn,(x,),20))
            record['reason']=_judge(record)
            report['rows'].append(record)
            print(label,tile,round(err,6),record['changes'],round(record['baseline_median_us']['1'],2),round(record['candidate_median_us']['1'],2),record['reason'],record['baseline_peak'],record['candidate_peak'],flush=True)
            Path('probe.json').write_text(json.dumps(report,allow_nan=False))
    print('PROBE_SHA',hashlib.sha256(Path('probe.json').read_bytes()).hexdigest())

if __name__=='__main__':probe()
