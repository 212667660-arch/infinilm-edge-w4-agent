import hashlib, json, time, torch, transformers
from pathlib import Path
from safetensors import safe_open
from torch import nn
from transformers import AutoTokenizer, Qwen3_5ForCausalLM
from transformers.models.qwen3_5 import modeling_qwen3_5 as q35
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
import c500_ct, transfer_ms as files

class W4Linear(nn.Module):
    def __init__(self,w,z,s):
        super().__init__()
        for k,t in [('packed',w),('zero',z),('scale',s)]:
            self.register_buffer(k,t)
    def forward(self,x):
        return nn.functional.linear(x,c500_ct.decode(self.packed,self.zero,self.scale))

def build(config):
    cfg=Qwen3_5TextConfig.from_dict(config)
    cfg._attn_implementation='sdpa'
    with torch.device('meta'):
        model=Qwen3_5ForCausalLM(cfg)
    model.model.rotary_emb=q35.Qwen3_5TextRotaryEmbedding(cfg,device='cuda')
    for layer in model.model.layers:
        if hasattr(layer,'linear_attn'):
            layer.linear_attn.causal_conv1d_fn=None
            layer.linear_attn.causal_conv1d_update=q35.torch_causal_conv1d_update
    return model.eval()

def layout(folder):
    cfg=json.loads((folder/'config.json').read_text())
    q=cfg['quantization_config']['config_groups']['group_0']
    w=q['weights']
    if (q['format'],w['num_bits'],w['group_size'],w['symmetric'])!=('pack-quantized',4,128,False):
        raise ValueError('expected asymmetric CT W4 G128')
    m=build(cfg['text_config'])
    index=json.loads((folder/'model.safetensors.index.json').read_text())['weight_map']
    remaining={k for k in index if not k.startswith(('model.visual.','mtp.'))}
    plan=[]
    for key,param in m.named_parameters():
        mod,attr=key.rsplit('.',1)
        source=key.replace('model.','model.language_model.',1)
        if source in remaining:
            remaining.remove(source)
            shard=index[source]
        else:
            layer=m.get_submodule(mod)
            if attr!='weight' or not isinstance(layer,nn.Linear) or layer.bias is not None:
                raise ValueError(source)
            attr=None
            shard=index[source+'_packed']
            for tail in ('_shape','_packed','_zero_point','_scale'):
                remaining.remove(source+tail)
                if index[source+tail]!=shard:
                    raise ValueError('split CT group: '+source)
        plan.append((shard,mod,attr,source,tuple(param.shape)))
    counts=(sum(t.numel() for t in m.parameters()),len(m.model.layers),len(plan),sum(e[2] is None for e in plan))
    if counts!=(26895998464,64,851,346) or remaining:
        raise ValueError((counts,len(remaining)))
    info=dict(zip(('parameters','layers','slots','quantized'),counts))
    print('TEXT_LAYOUT',info,flush=True)
    return m,plan,info

@torch.inference_mode()
def load(folder):
    start=time.monotonic()
    for name,(size,sha) in files.MS_FILES.items():
        p=folder/name
        if p.stat().st_size!=size or files.digest(p)!=sha:
            raise ValueError('checkpoint mismatch: '+name)
    model,plan,info=layout(folder)
    info.update(revision=files.MS_REV,device=torch.cuda.get_device_name(),torch=str(torch.__version__),transformers=transformers.__version__,sha256={n:h for n,(_,h) in files.MS_FILES.items() if n.endswith('.safetensors')})
    begin=time.monotonic()
    info['verify_s']=begin-start
    for file in info['sha256']:
        with safe_open(str(folder/file),framework='pt',device='cpu') as shard:
            for part,name,attr,source,shape in plan:
                if part!=file:
                    continue
                if attr:
                    t=shard.get_tensor(source)
                    if t.shape!=shape or t.dtype!=torch.bfloat16:
                        raise ValueError(f'invalid dense {source}: {t.shape} {t.dtype}')
                    setattr(model.get_submodule(name),attr,nn.Parameter(t.cuda(),requires_grad=False))
                else:
                    if tuple(shard.get_tensor(source+'_shape').tolist())!=shape:
                        raise ValueError('invalid CT dimensions: '+source)
                    w,z,s=(shard.get_tensor(source+k).cuda() for k in ('_packed','_zero_point','_scale'))
                    if w.shape!=(shape[0],shape[1]//8):
                        raise ValueError('invalid packed shape: '+source)
                    model.set_submodule(name,W4Linear(w,z,s))
    missing=[n for n,t in (*model.named_parameters(),*model.named_buffers()) if not t.is_cuda]
    if missing or sum(isinstance(m,W4Linear) for m in model.modules())!=info['quantized']:
        raise ValueError(f'unloaded: {missing[:4]}')
    tok=AutoTokenizer.from_pretrained(str(folder),local_files_only=True,trust_remote_code=False)
    torch.cuda.synchronize()
    info.update(load_s=time.monotonic()-begin,allocated_bytes=torch.cuda.memory_allocated(),runtime_sha256=files.digest(Path(__file__)),decoder_sha256=files.digest(Path(c500_ct.__file__)))
    return model.eval(),tok,info

@torch.inference_mode()
def generate(model,tok,prompt,limit=48):
    text=tok.apply_chat_template([{'role':'user','content':prompt}],tokenize=False,add_generation_prompt=True,enable_thinking=False)
    ids=tok(text,return_tensors='pt',add_special_tokens=False).input_ids.cuda()
    tokens=[]
    past=None
    torch.cuda.synchronize()
    start=time.monotonic()
    inputs=ids
    for i in range(limit):
        out=model(input_ids=inputs,past_key_values=past,logits_to_keep=1,use_cache=True)
        scores=out.logits[:,-1,:]
        if not torch.isfinite(scores).all():
            raise ValueError('non-finite logits')
        inputs=scores.argmax(dim=-1,keepdim=True)
        token=inputs.item()
        if i==0:
            first=time.monotonic()
        past=out.past_key_values
        tokens.append(token)
        if token in (248044,248046):
            break
    end=time.monotonic()
    answer=tok.decode(tokens,skip_special_tokens=True).strip()
    return dict(prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),input_tokens=ids.numel(),output_token_ids=tokens,response=answer,first_token_s=first-start,decode_s=end-first,stopped=tokens[-1] in (248044,248046))

def run(folder,awq_file,context,output):
    import c500_tune
    output=Path(output)
    output.mkdir(parents=True,exist_ok=False)
    model,tok,info=load(folder)
    (output/'load.json').write_text(json.dumps(info,indent=2))
    def reply(prompt):
        record=generate(model,tok,prompt)
        with (output/'generation.jsonl').open('a',encoding='utf-8') as fp:
            print(json.dumps(record,ensure_ascii=False,allow_nan=False),file=fp)
        print('QWEN_REPLY',record['input_tokens'],record['response'][:150],flush=True)
        return record['response']
    if reply('What is 19 + 23? Answer with only the integer.')!='42':
        raise ValueError('review generation before tuning')
    return c500_tune.run(context,awq_file,reply,output/'tuning')
