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
        for tile,warps in [(64,2),(128,2),(128,4),(256,4),(512,4)]:
            def after(x):return x @ unpack(w,z,s,tile,warps)
            if not torch.equal(fused(w,z,s,1024), unpack(w,z,s,tile,warps)):raise ValueError(label)
            a=after(x)
            err=float((a.float()-y.float()).norm()/y.float().norm())
            record=dict(label=label,tile=tile,warps=warps,k=w.size(0),n=s.size(1),l2=err,changes=int((a!=y).sum()),baseline_us={'1':[]},candidate_us={'1':[]})
            if not torch.equal(a,y):raise ValueError(record)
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
            print(label,tile,warps,round(err,6),record['changes'],round(record['baseline_median_us']['1'],2),round(record['candidate_median_us']['1'],2),record['reason'],record['baseline_peak'],record['candidate_peak'],flush=True)
            Path('probe.json').write_text(json.dumps(report,allow_nan=False))
    print('PROBE_SHA',hashlib.sha256(Path('probe.json').read_bytes()).hexdigest())

if __name__=='__main__':probe()
