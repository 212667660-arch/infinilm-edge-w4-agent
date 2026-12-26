"""Run short independent generation checks on the C500 only. AWQ unpack + BF16, not edge acceptance."""
import hashlib
import json
import os
from pathlib import Path
import sys

QUESTIONS = {
    'integer': ('What is 19 + 23? Answer with only the integer.', '42', [19, 17, 248046]),
    'zh': ('中国的首都是哪座城市？只回答城市名，不加标点。', '北京', [98116, 248046]),
    'en': ('What is the capital of France? Reply with only the city name, no punctuation.', 'Paris', [57590, 248046]),
    'code': ('In Python 3, what does print(len([2, 4, 6])) output? Reply with only the digit.', '3', [18, 248046]),
}


def load():
    os.environ.setdefault('MACA_PATH', '/opt/maca')
    os.environ['PATH'] = '/opt/maca/mxgpu_llvm/bin:/opt/maca/bin:/opt/mxdriver/bin:' + os.environ['PATH']
    import torch
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1 or 'C500' not in torch.cuda.get_device_name():
        raise RuntimeError('Only the single MetaX C500 is allowed')
    free, total = torch.cuda.mem_get_info()
    print('GPU', torch.cuda.get_device_name(), free, total, flush=True)
    if free < 28 << 30:
        raise RuntimeError('Insufficient free GPU memory')
    base = Path(os.environ.get('C500_WORK', '/data/contest_work'))
    lib = Path(__file__).resolve().parent
    archive = lib / 'artifacts/c500_mixed_runtime_20261223_r4'
    if archive.is_dir():
        plan = lib.parent / '_review_build/ms-687c9f99/mixed_slot_plan.json'
        audit = lib / 'artifacts/qwen38_ct_awq_full_verify_20261222.json'
    else:
        lib = archive = base / 'c500_mixed_bundle_1223_r4/agent_mvp'
        plan = base / 'mixed_code_1222/_review_build/ms-687c9f99/mixed_slot_plan.json'
        audit = base / 'qwen38_ct_awq_full_verify_20261222.json'
    for path, h in [(lib/'c500_mixed_text.py', '31ac168da6b4ca571bb8d60e2ce7a485de977839403a37204c4f9ab733210d1f'),
                    (archive/'c500_text.py', '49d06b9244d132a7c21227bd6a4fd75d704130d47399b2e8788ba04625742767'),
                    (lib/'c500_awq.py', 'a76b32c14e807bb93b1eb8cd1646599fe6ede116aef5f2810a1d49a65985c91f')]:
        if hashlib.sha256(path.read_bytes()).hexdigest() != h:
            raise ValueError('Changed C500 implementation: '+path.name)
    sys.path[:0] = [str(archive), str(lib)]
    import c500_awq
    q = torch.full((128, 1), 0x33333333, device='cuda', dtype=torch.int32)
    z = torch.full((1, 1), 0x11111111, device='cuda', dtype=torch.int32)
    s = torch.full((1, 8), 0.5, device='cuda', dtype=torch.bfloat16)
    test = c500_awq.fused(q, z, s, 1024)
    if not test.is_cuda or test.shape != (128, 8) or not (test == 1).all().item():
        raise ValueError('C500 AWQ smoke check failed')
    print('C500 AWQ smoke OK', flush=True)
    import c500_mixed_text as runtime
    model, tok, info = runtime.load(os.environ.get('C500_SOURCE', '/data/qwen38-ms-687c9f99'),
        os.environ.get('C500_MIXED', base/'mixed_text_1222'), plan=plan, audit=audit)
    if info['quantized'] != 346 or info['awq_hash_matches'] != 1320 or info['bf16_raw_matches'] != 507:
        raise ValueError('Incomplete model')
    with open('load.json', 'x') as f:
        json.dump(info, f, allow_nan=False, indent=2)
    return model, tok, runtime


def check(key, record):
    prompt, expected, ids = QUESTIONS[key]
    return (record['prompt_sha256'] == hashlib.sha256(prompt.encode()).hexdigest() and
            record['response'] == expected and record['output_token_ids'] == ids and
            record['stopped'] is True and record['first_token_s'] > 0 and record['decode_s'] > 0)


def main():
    model, tok, runtime = load()
    passed = []
    with open('generation.jsonl', 'x', encoding='utf8') as out:
        for key, (prompt, _, _) in QUESTIONS.items():
            row = runtime.generate(model, tok, prompt, 4)
            ok = check(key, row)
            line = json.dumps(dict(case=key, passed=ok, **row), ensure_ascii=False, allow_nan=False)
            print(line, file=out, flush=True)
            os.fsync(out.fileno())
            print(line, flush=True)
            passed.append(ok)
    print('C500_HOLDOUT', sum(passed), '/', len(passed), flush=True)
    if not all(passed):
        raise ValueError('Generation did not match all expected answers')


if __name__ == '__main__':
    main()
