"""One CPU prefill to rank allowed layer settings. No candidate code is executed here."""
import argparse
import json
import time
from hashlib import sha256
from pathlib import Path


OPTIONS = {'A': (64, True), 'B': (8, True), 'C': (16, True), 'D': (32, True)}
CONTROL = 'What is 19 + 23? A:39 B:42 C:45 D:48. Reply only A, B, C or D.'


def request(trials):
    tried = {t['letter'] for t in trials}
    choices = [a for a in OPTIONS if a not in tried]
    if not choices:
        raise ValueError('No untried configuration')
    history = '; '.join(f"{t['letter']}:{t['feedback']}" for t in trials) or 'none'
    prompt = ('Optimize CPU state update in a Qwen W4 layer. Prefill lengths 1,4,7,8 then single tokens. '
              'Replace grouped conv1d with four taps. Delta-rule chunks pad to block size. '
              'Need bitwise equal outputs and caches, then minimize latency. Baseline block 64. '
              f'Measurements: {history}. Pick next block: ' +
              ' '.join(f'{a}:{OPTIONS[a][0]}' for a in choices) + '. Reply with one letter only.')
    return {'prompt': prompt, 'choices': choices}


def selected(req, scores):
    import math
    if (not isinstance(scores, dict) or set(scores) != set(req['choices']) or
            any(type(x) not in (float, int) or not math.isfinite(x) for x in scores.values())):
        raise ValueError('Expected one finite logit per allowed choice')
    return max(req['choices'], key=scores.get)


def rank(folder, req, output):
    import torch
    import c500_text
    import fetch_qwen38 as files
    if output.exists() or not (folder / 'model.safetensors.index.json').is_file():
        raise ValueError('Expected new output and pinned text model directory')
    if (not req['choices'] or not set(req['choices']) <= OPTIONS.keys() or
            len(set(req['choices'])) != len(req['choices']) or len(req['prompt']) > 1200):
        raise ValueError('Invalid rank request')
    print('CHECKPOINT', files.MS_REV, 'threads', torch.get_num_threads(), flush=True)
    model, tok, info = c500_text.load(folder, device='cpu')
    if info['revision'] != files.MS_REV or info['device'] != 'cpu':
        raise ValueError('Unverified CPU model')
    token_ids = {a: tok.encode(a, add_special_tokens=False) for a in OPTIONS}
    if any(len(v) != 1 for v in token_ids.values()) or len(set(v[0] for v in token_ids.values())) != 4:
        raise ValueError('Expected distinct single-token letters')
    prompts = [tok.apply_chat_template([{'role':'user', 'content':p}], tokenize=False,
               add_generation_prompt=True, enable_thinking=False) for p in (CONTROL, req['prompt'])]
    tok.padding_side = 'left'
    batch = tok(prompts, return_tensors='pt', padding=True, add_special_tokens=False)
    if batch.input_ids.shape[1] > 384:
        raise ValueError('Prompt too long')
    start = time.monotonic()
    for i, layer in enumerate(model.model.layers):
        if i in (0, 3, 15, 31, 47, 63):
            layer.register_forward_hook(lambda m, a, o, i=i: print('LAYER', i, round(time.monotonic()-start, 2), flush=True))
    with torch.inference_mode():
        scores = model(input_ids=batch.input_ids, attention_mask=batch.attention_mask,
                       use_cache=False, logits_to_keep=1).logits[:, -1].float()
    if scores.shape != (2, model.config.vocab_size) or not torch.isfinite(scores).all():
        raise ValueError('Invalid logits')
    def choices(i, letters):
        return {a:float(scores[i, token_ids[a][0]]) for a in letters}
    check = choices(0, OPTIONS)
    values = choices(1, req['choices'])
    result = dict(request=req, control=check, logits=values, token_ids=token_ids, info=info,
                  input_lengths=batch.attention_mask.sum(-1).tolist(), response=selected(req, values),
                  top_ids=scores.argmax(-1).tolist(), elapsed_s=time.monotonic()-start,
                  sources={n:files.digest(Path(__file__).with_name(n)) for n in
                           ('layer_proposal.py','c500_text.py','qwen_w4.py','fetch_qwen38.py')},
                  scope='CPU constrained next-token rank, W4 expanded in BF16 blocks', native_w4=False)
    with output.open('x', encoding='utf8') as f:
        json.dump(result, f, allow_nan=False, indent=2)
    if selected({'choices':list(OPTIONS)}, check) != 'B':
        raise ValueError('Arithmetic control failed')
    print('RANKED', result['response'], sha256(output.read_bytes()).hexdigest(), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('model', type=Path)
    p.add_argument('request', type=Path)
    p.add_argument('output', type=Path)
    args = p.parse_args()
    rank(args.model, json.loads(args.request.read_bytes()), args.output)
