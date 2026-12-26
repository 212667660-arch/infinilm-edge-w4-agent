"""Independent longer requests; stop on any changed token or missing end marker."""
import hashlib,json,sys,time
from pathlib import Path

DIR=Path(__file__).resolve().parent
if not (DIR/'c500_vector.py').is_file():
    DIR=Path('/data/contest_work/qwen_jobs/r30_c500_01')
QUESTIONS={
 'reverse': ('Reverse the order of the following words and output only the reversed list, with one space between words and no punctuation: red blue green gold black white', 'white black gold green blue red'),
 'copy': ('只复述双引号内的文字，不要引号和解释：“这是一段用于检测推理引擎多步生成结果是否一致的短文本。”', '这是一段用于检测推理引擎多步生成结果是否一致的短文本。'),
 'python': ('In Python 3, print([i*i for i in range(1, 7)]) produces one line. Return that exact line only, no markdown, no explanation.', '[1, 4, 9, 16, 25, 36]'),
}

def main():
    sys.path.insert(0,str(DIR))
    import c500_holdout as h
    import c500_vector as v
    import torch
    policy = DIR/'artifacts/c500_vector_20261226/r30_c500_01/result.json'
    raw=(policy if policy.is_file() else DIR/'result.json').read_bytes()
    result=json.loads(raw)
    if (hashlib.sha256(raw).hexdigest()!='4cf80b864d55b345400bdd986e5073141c4745c071073cc0a8c5ec0cc35e4f32'
        or result['reason']!='accepted' or result['config']!=[512,4] or result['verified_modules']!=346):
        raise ValueError('No verified policy')
    model,tok,runtime=h.load()
    from w4_search import _judge
    cls=runtime.AWQLinear
    original=cls.dense_kn
    def optimized(layer):return v.unpack(layer.qweight,layer.qzeros,layer.scales,*result['config'])
    methods={'baseline':original,'candidate':optimized}
    refs={}
    all_times={s+'_us':{k:[] for k in QUESTIONS} for s in methods}
    try:
        with open('trials.jsonl','x',encoding='utf8') as f:
            for i in range(-1,9):
                for side in list(methods)[::1 if i%2==0 else -1]:
                    cls.dense_kn=methods[side]
                    rows={}
                    for key,(prompt,expected) in QUESTIONS.items():
                        torch.cuda.synchronize()
                        start=time.perf_counter_ns()
                        r=runtime.generate(model,tok,prompt,64)
                        torch.cuda.synchronize()
                        r['us']=(time.perf_counter_ns()-start)/1000
                        r['correct']=r['response']==expected
                        if i==-1:print(key,side,r['response'],len(r['output_token_ids']),r['correct'],flush=True)
                        if (not r['correct'] or not r['stopped'] or r['output_token_ids'][-1:] != [248046]
                                or refs.setdefault(key,r['output_token_ids']) != r['output_token_ids']):
                            raise ValueError(r)
                        rows[key]=r
                        if i>=0:all_times[side+'_us'][key].append(r['us'])
                    print(json.dumps(dict(pair=i,side=side,rows=rows),ensure_ascii=False,allow_nan=False),file=f,flush=True)
                    print(i,side,round(sum(r['us'] for r in rows.values())/1e6,4),flush=True)
    finally:
        cls.dense_kn=original
    all_times['reason']=_judge(all_times)
    all_times['tokens']=refs
    all_times['task_correct']={k:tok.decode(tokens,skip_special_tokens=True).strip()==QUESTIONS[k][1] for k,tokens in refs.items()}
    all_times['trials_sha256']=hashlib.sha256(Path('trials.jsonl').read_bytes()).hexdigest()
    Path('result.json').write_text(json.dumps(all_times,allow_nan=False))
    print('FINAL',all_times['reason'],all_times['task_correct'],all_times['latency_reduction'],all_times['trials_sha256'],hashlib.sha256(Path('result.json').read_bytes()).hexdigest(),flush=True)

if __name__=='__main__':main()
