"""Offline evidence checks: no GPU, network or re-timing required."""
import json
import shutil
import tempfile
import unittest
from pathlib import Path

import torch

import edge_w4_decoder as decoder


class DecoderReplayTest(unittest.TestCase):
    def test_full_stack_rejects_changed_input_layer_cache_or_timing(self):
        import edge_w4_evolve as e
        stack = e.stack
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            for key in ('integer', 'letter'):
                shutil.copyfile(stack.OUTPUT / (key+'.json'), out / (key+'.json'))
            self.assertTrue(stack.audit(out)['passed'])
            for change in ('input', 'layer', 'cache'):
                data = e.read_json(stack.OUTPUT / 'integer.json')
                if change == 'input':
                    data['input_ids'][0] += 1
                elif change == 'layer':
                    del data['steps'][0]['layers'][31]
                else:
                    data['cache_sha256'][1].pop()
                decoder.write_json(out / 'integer.json', data)
                with self.assertRaises(ValueError):
                    stack.audit(out)
            for name in ('rank.json', 'warmup.json', 'samples.json'):
                shutil.copyfile(e.OUTPUT / name, out / name)
            self.assertEqual(e.audit(out), e.read_json(e.OUTPUT/'result.json'))
            for change in ('reverse', 'digest', 'slow'):
                data = e.read_json(e.OUTPUT/'samples.json')
                if change == 'reverse':
                    data['trials'][3].reverse()
                elif change == 'digest':
                    data['trials'][0][1]['cases']['letter']['sha256'] = '0'*64
                else:
                    for pair in data['trials']:
                        for row in pair:
                            if row['side'] == 'B':
                                row['cases']['letter']['us'] = 16e6
                                row['cases']['integer']['us'] = 10e6
                decoder.write_json(out/'samples.json', data)
                if change == 'slow':
                    self.assertFalse(e.audit(out)['accepted'])
                    self.assertEqual(e.audit(out)['regressions'], ['letter'])
                else:
                    with self.assertRaises(ValueError):
                        e.audit(out)

    def test_stack_slot_coverage_and_incremental_attention(self):
        import edge_w4_stack as stack
        refs = stack.mix.reference(stack.mix.AUDIT)
        fields = [key for i in range(1, 64) for _, keys, _ in stack.parts(i, refs) for key in keys]
        self.assertEqual(len(fields), 1320)
        self.assertEqual(set(fields), set(refs))
        gen = torch.Generator().manual_seed(728)
        w = {f'{name}_proj.weight': torch.randn(n, 32, generator=gen).bfloat16() * .03
             for name, n in [('q', 12288), ('k', 1024), ('v', 1024)]}
        w.update({k+'_norm.weight': torch.randn(256, generator=gen).bfloat16() * .1 for k in 'qk'})
        x = torch.randn(11, 32, generator=gen).bfloat16()
        ref, cache = stack.attention(x, w, None)
        prefix, prior = stack.attention(x[:-1], w, None)
        last, actual = stack.attention(x[-1:], w, prior)
        self.assertTrue(torch.equal(torch.cat([prefix, last]), ref))
        self.assertTrue(all(torch.equal(a, b) for a, b in zip(cache, actual)))
        self.assertFalse(torch.equal(stack.attention(x[-1:], w, None)[0], last))
        with self.assertRaises(ValueError):
            stack.attention(x[-2:], w, prior)

    def test_prefill_rejects_stale_feedback_changed_scores_and_missing_cache(self):
        import edge_w4_prefill as p
        ref = p.arrivals.reference(*p.text.setup())
        retry = p.request(ref, retry=True)
        self.assertEqual(retry['choices'], ['C', 'D'])
        self.assertIn('10/24 mismatches', retry['prompt'])
        self.assertIn('cache differed for zh_4, en_4', retry['prompt'])
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            rank = p.read_json(p.OUTPUT / 'rank.json')
            with self.assertRaisesRegex(ValueError, 'scoring request'):
                p.verify_rank(rank, retry)
            rank['logits']['C'] = 30
            decoder.write_json(folder / 'rank.json', rank)
            with self.assertRaisesRegex(ValueError, 'logit'):
                p.run(folder, ref)
            shutil.copyfile(p.OUTPUT / 'rank.json', folder / 'rank.json')
            data = p.read_json(p.OUTPUT / 'checks.json')
            del data['rows']['zh_4']['state0']
            decoder.write_json(folder / 'checks.json', data)
            with self.assertRaisesRegex(ValueError, 'incomplete checks'):
                p.run(folder, ref)
            retry_rank = p.read_json(p.RETRY / 'rank.json')
            retry_rank['logits']['C'] += 1
            self.assertEqual(p.verify_rank(retry_rank, retry), 'C')
            decoder.write_json(folder / 'rank.json', retry_rank)
            shutil.copyfile(p.RETRY / 'checks.json', folder / 'checks.json')
            with self.assertRaisesRegex(ValueError, 'Wrong rank'):
                p.run(folder, ref, retry=True)

    def test_staggered_requests_cannot_hide_a_regression_or_drop_a_frame(self):
        import edge_w4_arrivals as a
        ref = a.reference(*a.text.setup())
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            data = a.read_json(a.OUTPUT / 'samples.json')
            group = data['groups']['churn']
            for trial in group['trials']:
                if trial['side'] == 'both':
                    trial['request_us']['en_22'] = trial['us'] * .9
            decoder.write_json(folder / 'samples.json', data)
            result = a.audit(folder, ref)
            self.assertFalse(result['accepted'])
            self.assertIn('en_22', result['results']['churn']['regressions'])
            group['ticks'][7].pop('en_22')
            decoder.write_json(folder / 'samples.json', data)
            with self.assertRaisesRegex(ValueError, 'arrival'):
                a.audit(folder, ref)

    def test_batch_replay_requires_complete_order_and_matching_caches(self):
        import edge_w4_batch as b
        config, evidence = b.text.setup()
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            for two, source in [(False, b.OUTPUT), (True, b.TWO)]:
                for change in (lambda g: g['trials'].pop(),
                               lambda g: g['trials'][0].update(output_sha256='0' * 64),
                               lambda g: g.update(order_sha256='0' * 64),
                               lambda g: g['trials'][1].update(us=float('inf'))):
                    data = b.read_json(source / 'samples.json')
                    change(next(iter(data['groups'].values())))
                    (folder / 'samples.json').write_text(json.dumps(data), encoding='utf8')
                    with self.assertRaises(ValueError):
                        b.audit(folder, config, evidence, two)
            data = b.read_json(b.TWO / 'samples.json')
            _, targets = b.inputs('stream')
            targets['zh_1']['state0'] = targets['en_4']['state0']
            data['groups']['stream']['trials'][-1]['output_sha256'] = b.signature(targets)
            decoder.write_json(folder / 'samples.json', data)
            with self.assertRaisesRegex(ValueError, 'cache'):
                b.audit(folder, config, evidence, True)

    def test_paired_trial_rejects_changed_build_or_missing_control(self):
        import edge_w4_paired as paired
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            shutil.copy(paired.OUTPUT / 'candidate.patch', temp)
            for change in (lambda r: r['build']['sources'].update({'w4_fixture.hpp': '0' * 64}),
                           lambda r: r['records'][0]['timing']['control']['1'].pop()):
                data = json.loads((paired.OUTPUT / 'samples.json').read_bytes())
                change(data)
                decoder.write_json(folder / 'samples.json', data)
                with self.assertRaises(ValueError):
                    paired.audit(folder)

    def test_native_replay_requires_complete_pairs_and_correct_outputs(self):
        import edge_w4_native_agent as native
        if not (native.OUTPUT / 'result.json').exists():
            self.skipTest('r18 evidence not installed')
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'samples.json'
            shutil.copy(native.OUTPUT / 'candidate.patch', tmp)
            shutil.copy(native.OUTPUT / 'samples.json', path)
            self.assertEqual(native.audit(Path(tmp)), json.loads((native.OUTPUT / 'result.json').read_bytes()))
            for edit in (lambda runs: runs.pop(), lambda runs: runs[1].update(sha256='0' * 64)):
                data = json.loads((native.OUTPUT / 'samples.json').read_bytes())
                edit(data['records'][-1]['runs'])
                decoder.write_json(path, data)
                with self.assertRaises(ValueError):
                    native.audit(Path(tmp))

    def test_resident_replay_rejects_changed_evidence(self):
        import edge_w4_resident as resident
        if not (resident.OUTPUT / 'verified.json').is_file():
            self.skipTest('r14 evidence not installed')
        config, evidence = resident.text.setup()
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / 'resident'
            shutil.copytree(resident.OUTPUT, folder)
            result = resident.audit(folder, config, evidence)
            self.assertEqual(result, resident.read_json(folder / 'verified.json'))
            path = folder / 'result.json'
            original = resident.read_json(path)
            original['samples_us']['reuse'].pop()
            decoder.write_json(path, original)
            with self.assertRaisesRegex(ValueError, 'samples'):
                resident.audit(folder, config, evidence)
            with self.assertRaisesRegex(ValueError, 'one token'):
                decoder.step(None, torch.ones(2, 5120, dtype=torch.bfloat16), {}, config, cache=())

    def test_text_boundary_and_cache(self):
        import edge_w4_text as text
        if not (text.OUTPUT / 'result.json').exists():
            self.skipTest('r13 evidence not installed')
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / 'text'
            shutil.copytree(text.OUTPUT, folder)
            result = text.audit(folder)
            self.assertEqual((result['fixed_passed'], result['guarded_passed']), (18, 24))
            self.assertEqual([r['prefix'] for r in result['runs'] if not r['winner']['exact']],
                             [17, 27, 17, 22, 17, 28])
            file = folder / 'zh_guarded.json'
            edited = json.loads(file.read_bytes())
            edited['runs'][6]['state'][1] = '0' * 64
            file.write_text(json.dumps(edited), encoding='utf8')
            self.assertFalse(text.audit(folder)['accepted'])

    def test_saved_decisions_and_rejection(self):
        source = decoder.ART / "edge_w4_decoder_local_20261225_r7"
        if not (source / "result.json").is_file():
            self.skipTest("local r7 evidence not installed")
        refs = decoder.references()
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "evidence"
            shutil.copytree(source, folder)
            choice, record = decoder.verified_choice(folder, refs)
            self.assertEqual(choice, [16, True])
            rejected = record["search"]["trials"][1]
            for pre in decoder.PREFIXES:
                def load(name):
                    return decoder.bf16((folder / f"{name}prefix{pre}.bf16").read_bytes(), 5120)
                actual = decoder.difference(load("chunk8_"), load(""))
                self.assertEqual(actual["changed"], 0 if pre == 1 else 1606)
                self.assertEqual(actual["byte_equal"], rejected["layer_vs_baseline"][str(pre)]["byte_equal"])
            path = folder / "result.json"
            original = path.read_bytes()
            for change in (lambda s: s.update(winner=8), lambda s: s.update(complete=False),
                           lambda s: s["trials"][1].update(accepted=True),
                           lambda s: s["trials"][2].pop("recheck"),
                           lambda s: s["trials"][2]["recheck"]["candidate_us"]["4"].clear(),
                           lambda s: s["trials"][2]["recheck"]["candidate_us"].update({"1": [1e10]*9})):
                edited = json.loads(original)
                change(edited["search"])
                path.write_text(json.dumps(edited), encoding="utf-8")
                with self.assertRaises(ValueError):
                    decoder.verified_choice(folder, refs)
            path.write_bytes(original)
            (folder / "prefix4.bf16").write_bytes(b"truncated")
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                decoder.verified_choice(folder, refs)

    def test_one_bad_token_cannot_hide_in_the_average(self):
        refs = {pre: torch.ones(8, 1) for pre in decoder.PREFIXES}
        values = {pre: x.clone() for pre, x in refs.items()}
        values[4][-1] += 0.02
        row = decoder.assess(values, refs)[4]
        self.assertLess(row["relative_l2"], decoder.probe.LIMIT)
        self.assertFalse(row["passed"])

    def test_holdout_replay_rejects_changed_tensor(self):
        import edge_w4_holdout as holdout
        prefix = 'edge_w4_decoder_local_20261225_'
        search, saved, replay = [decoder.ART / (prefix + suffix) for suffix in ('r7', 'r10_holdout', 'r11_compare')]
        if not (replay / 'result.json').exists():
            self.skipTest('r11 evidence not installed')
        with tempfile.TemporaryDirectory() as tmp:
            copy = Path(tmp) / 'replay'
            shutil.copytree(replay, copy)
            result = holdout.audit(search, saved, copy)
            self.assertTrue(result['accepted'])
            self.assertEqual(len(result['runs']), 12)
            path = copy / 'seed401_pre4.bf16'
            data = bytearray(path.read_bytes())
            data[0] ^= 1
            path.write_bytes(data)
            with self.assertRaisesRegex(ValueError, 'seed401_pre4'):
                holdout.audit(search, saved, copy)

    def test_layer_proposals_cannot_change_choice_or_ignore_feedback(self):
        import edge_w4_agent as agent
        from layer_proposal import request
        source = decoder.ART / 'edge_w4_decoder_local_20261225_r12_agent'
        search = decoder.ART / 'edge_w4_decoder_local_20261225_r7'
        if not (source / 'rank1.json').exists():
            self.skipTest('Model-ranked evidence not installed')
        first = agent.read_json(source / 'rank1.json')
        self.assertEqual(agent.verify_rank(first, request([])), 'B')
        for patch in (dict(response='C'), dict(control=dict(A=22, B=0, C=1, D=2)),
                      dict(logits=dict(A=0, B=float('nan'), C=0, D=0)), dict(sources={})):
            with self.assertRaises(ValueError):
                agent.verify_rank(dict(first, **patch), request([]))
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp) / 'session'
            shutil.copytree(source, folder)
            (folder / 'request2.json').write_bytes((folder / 'request1.json').read_bytes())
            with self.assertRaisesRegex(ValueError, 'Stale prompt'):
                agent.drive(folder, search, 2)
