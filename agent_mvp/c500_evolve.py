"""Select a C500 AWQ unpack policy from measured data, then compare full generations."""
from pathlib import Path
from hashlib import sha256
import json, math, sys, time
from statistics import median
import c500_holdout as holdout
import c500_vector as vector
import torch

OPTIONS={'A':(128,2),'B':(256,4),'C':(512,4)}
PROFILE='521e50e2efa0192c360a5e43aa471120a4b44db3d789073a01276872cdb7d881'

def save(name,data):
    p=Path(name+'.json')
    tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(data,allow_nan=False,ensure_ascii=False))
    tmp.replace(p)


def rank(model,tok,path):
    raw=path.read_bytes()
    if sha256(raw).hexdigest()!=PROFILE:raise ValueError('unverified feedback')
    rows=json.loads(raw)['rows']
    descriptions=[]
    for option, cfg in OPTIONS.items():
        selected=[r for r in rows if (r['tile'],r['warps'])==cfg]
        if len({r['label'] for r in selected})!=5 or any(r['changes'] or r['reason']!='accepted' for r in selected):raise ValueError(cfg)
        total=sum(median(r['candidate_us']['1']) for r in selected)
        descriptions.append(f'{option}: pack {cfg[0]}, warps {cfg[1]}, total {total:.1f} us')
    prompt='Choose the fastest exact Qwen W4 unpack configuration on MetaX C500. Five measured projection latencies summed; lower is better. '+'; '.join(descriptions)+'. Reply only A, B or C.'
    text=tok.apply_chat_template([{'role':'user','content':prompt}],tokenize=False,add_generation_prompt=True,enable_thinking=False)
    ids=tok(text,return_tensors='pt',add_special_tokens=False).input_ids.cuda()
    scores=model(input_ids=ids,logits_to_keep=1,use_cache=False).logits[0,-1].float()
    if not torch.isfinite(scores).all():raise ValueError('non-finite logits')
    logits={k:float(scores[tok.encode(k,add_special_tokens=False)[0]]) for k in OPTIONS}
    winner=max(logits,key=logits.get)
    save('rank',dict(prompt=prompt,profile=PROFILE,logits=logits,choice=winner,config=OPTIONS[winner],top_id=int(scores.argmax())))
    print('RANK',prompt,logits,winner,flush=True)
    return OPTIONS[winner]


@torch.inference_mode()
def run(profile):
    model,tok,runtime=holdout.load()
    from w4_search import _judge
    pack,warps=rank(model,tok,profile)
    cls=runtime.AWQLinear
    original=cls.dense_kn
    def optimized(layer):return vector.unpack(layer.qweight,layer.qzeros,layer.scales,pack,warps)
    count=0
    for layer in model.modules():
        if isinstance(layer,cls):
            if not torch.equal(original(layer).view(torch.uint8),optimized(layer).view(torch.uint8)):
                raise ValueError('changed weights '+str(count))
            count+=1
    if count!=346:raise ValueError(count)
    print('BYTE_EXACT',count,flush=True)
    methods={'baseline':original,'candidate':optimized}
    samples=[]
    def measure(side):
        cls.dense_kn=methods[side]
        batch={}
        for key,(prompt,_,_) in holdout.QUESTIONS.items():
            torch.cuda.synchronize()
            start=time.perf_counter_ns()
            row=runtime.generate(model,tok,prompt,4)
            torch.cuda.synchronize()
            row['us']=(time.perf_counter_ns()-start)/1e3
            if not holdout.check(key,row):raise ValueError((key,row))
            batch[key]=row
        return dict(side=side,cases=batch)
    try:
        for i in range(-1,9):
            pair=[measure(s) for s in list(methods)[::1 if i%2==0 else -1]]
            if i<0:save('warmup',pair)
            else:
                samples.append(pair)
                save('samples',samples)
            print('PAIR',i,[(r['side'],round(sum(c['us'] for c in r['cases'].values())/1e6,4)) for r in pair],flush=True)
    finally:
        cls.dense_kn=original
    result={side+'_us':{k:[r['cases'][k]['us'] for pair in samples for r in pair if r['side']==side] for k in holdout.QUESTIONS} for side in methods}
    result['reason']=_judge(result)
    result.update(verified_modules=count,config=[pack,warps],native_w4=False,official_edge_verified=False)
    save('result',result)
    print('RESULT',result['reason'],result['latency_reduction'],result['baseline_median_us'],result['candidate_median_us'],flush=True)
    print('DIGEST',{p.name:sha256(p.read_bytes()).hexdigest() for p in Path('.').glob('*.json')},flush=True)

if __name__=='__main__':run(Path(sys.argv[1]))
