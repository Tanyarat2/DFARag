"""Missing checkpoints must not silently erase previously recorded conversations."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from Question_generation.B2 import evidence_guided as b2
from Question_generation.B2.build_viewer import build_report
from Question_generation.B2.recover_cached_run import CacheOnlyRunner, recover_cached_run
from .test_b2_evidence_guided import prepared, FakeRunner, fake_classifier


def cases():
    result = []
    for cid, number in [('a', 'C11'), ('b', 'C15'), ('c', 'C17')]:
        case = copy.deepcopy(prepared())
        case.update(query_id=f'Raptor:{cid}#1', conversation_id=cid, conversation_number=number)
        result.append(case)
    return result


def record_three(root, selected):
    for i, case in enumerate(selected, 1):
        b2.run_case(case, FakeRunner(), root / 'cases' / f'case_{i:03d}', classifier=fake_classifier)
    return b2.collect_results(root, selected, 'dynamic', 3)


class ReportRecoveryTests(unittest.TestCase):
    def test_missing_two_checkpoints_preserves_all_conversations_from_aggregate(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            selected = cases()
            original = record_three(root, selected)
            for i in (1, 2):
                (root / 'cases' / f'case_{i:03d}' / 'record.json').unlink()
            restored = b2.collect_results(root, selected, 'dynamic', 3)
            self.assertEqual(restored, original)
            summary = json.loads((root / 'summary.json').read_text(encoding='utf-8'))
            self.assertEqual(summary['recorded_cases'], 3)
            self.assertEqual(summary['cases_preserved_from_aggregate'], [c['query_id'] for c in selected[:2]])
            self.assertEqual(len(json.loads((root / 'conversations.json').read_text(encoding='utf-8'))), 3)
            # Metadata can be unavailable after cleanup; the actual report data still holds all turns.
            source = root / 'source.json'
            source.write_text('[]', encoding='utf-8')
            page = build_report(root, source).read_text(encoding='utf-8')
            for number in ('C11', 'C15', 'C17'):
                self.assertIn(number, page)
            self.assertIn('selected>All conversations and turns', page)

    def test_missing_flat_record_can_be_recovered_from_existing_grouped_report(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            selected = cases()
            original = record_three(root, selected)
            (root / 'diagnostic_results.json').write_text(json.dumps(original[2:]), encoding='utf-8')
            (root / 'cases' / 'case_001' / 'record.json').unlink()
            self.assertEqual(b2.collect_results(root, selected, 'dynamic', 3), original)

    def test_wrong_budget_or_checkpoint_identity_cannot_overwrite_saved_results(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            selected = cases()
            record_three(root, selected)
            (root / 'cases' / 'case_001' / 'record.json').unlink()
            before = (root / 'diagnostic_results.json').read_bytes()
            with self.assertRaisesRegex(ValueError, 'refusing to overwrite'):
                b2.collect_results(root, selected, 'dynamic', 6)
            self.assertEqual((root / 'diagnostic_results.json').read_bytes(), before)
            # A checkpoint in the wrong numbered slot must not masquerade as another case.
            record = json.loads((root / 'cases' / 'case_003' / 'record.json').read_text(encoding='utf-8'))
            (root / 'cases' / 'case_001' / 'record.json').write_text(json.dumps(record), encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'different case'):
                b2.collect_results(root, selected, 'dynamic', 3)
            self.assertEqual((root / 'diagnostic_results.json').read_bytes(), before)

    def test_cache_recovery_uses_only_exact_hashes_including_known_legacy_repairs(self):
        settings = b2.EvidenceGuidedRunner(None, 'test', 'test', 'test', 'test').model_settings
        prompt, role = 'Original request\nFORMAT/EVIDENCE REPAIR: exact quote required', 'record_answer'
        key = b2.fingerprint({'role': role, 'prompt': prompt, 'settings': settings[role],
                              'limit': settings[role]['max_completion_tokens']})
        cache = {key: {'role': role, 'raw': '{"saved":"reply"}'}}
        runner = CacheOnlyRunner(settings, cache)
        raw, info = runner._text(role, prompt + '\nEXACT-COPY REPAIR CONTRACT:\n{"guide":"new"}')
        self.assertEqual(raw, cache[key]['raw'])
        self.assertTrue(info['cache_hit'])
        self.assertEqual(runner.replay_requests[-1]['variant'], 'legacy_answer_repair')
        with self.assertRaisesRegex(RuntimeError, 'No exact cached request'):
            runner._text(role, 'A different request')
        with self.assertRaisesRegex(RuntimeError, 'prohibits API'):
            runner._request('any', 'model', 'prompt', 100)
        self.assertEqual(cache, {key: {'role': role, 'raw': '{"saved":"reply"}'}})

    def test_cache_miss_does_not_publish_partial_reconstruction_or_replace_surviving_case(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            selected = cases()
            settings = b2.EvidenceGuidedRunner(None, 'test', 'test', 'test', 'test').model_settings
            folder = root / 'cases' / 'case_003'
            folder.mkdir(parents=True)
            case = selected[2]
            record = {'query_id': case['query_id'], 'model_settings': settings,
                      'input_signature': b2.fingerprint({'case': case, 'settings': settings, 'strategy': 'dynamic', 'budget': 3})}
            checkpoint = folder / 'record.json'
            checkpoint.write_text(json.dumps(record), encoding='utf-8')
            before = checkpoint.read_bytes()
            (root / 'request_cache.json').write_text('{}', encoding='utf-8')
            source = root / 'source.json'
            source.write_text('[]', encoding='utf-8')
            with patch('Question_generation.B2.recover_cached_run.load_evidence_cases', return_value=selected):
                with self.assertRaisesRegex(RuntimeError, 'No exact cached request'):
                    recover_cached_run(root, source, budget=3)
            self.assertEqual(checkpoint.read_bytes(), before)
            self.assertFalse((root / 'cases' / 'case_001').exists())
            self.assertFalse((root / 'inputs.json').exists())
            self.assertEqual((root / 'request_cache.json').read_text(encoding='utf-8'), '{}')


if __name__ == '__main__':
    unittest.main()
