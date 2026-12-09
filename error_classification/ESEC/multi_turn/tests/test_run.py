"""mt_v1: offline, synthetic data only (the shared multi-turn fixtures)."""
import copy
import json
import socket
import unittest
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

from error_classification.evidence_staged_method.data.multiturn import build_mtrag_case_input
from error_classification.evidence_staged_method.pipeline import staged
from error_classification.evidence_staged_method.evidence import conversation_scope
from error_classification.ESEC.multi_turn import resolver as rc
from error_classification.ESEC.multi_turn import run as run_mt_v1
from tests.test_multiturn_classification import row, resolution, OfflineRunner

ROOT = Path(__file__).resolve().parents[4]


def with_background(case, background):
    value = resolution(case)
    value['evidence'] = [{'history_ref': 'h0'}]
    value.update(background=background, unresolved_terms=[], ambiguity_basis=None)
    return value


class Replies:
    def __init__(self, outputs):
        self.outputs, self.requests = iter(outputs), []
    def ask_json(self, **request):
        self.requests.append(copy.deepcopy(request))
        return {'parsed': copy.deepcopy(next(self.outputs))}


class V1Runner(OfflineRunner):
    def ask_json(self, **request):
        if request['stage'].startswith('multiturn_information_need'):
            self.requests.append(copy.deepcopy(request))
            return {'parsed': with_background(self.case, [{'text': 'Earlier topic', 'history_ref': 'h1'}])}
        return super().ask_json(**request)


class MtV1Tests(unittest.TestCase):
    def setUp(self):
        for target, name in [(socket.socket, 'connect'), (socket, 'create_connection')]:
            block = patch.object(target, name, side_effect=AssertionError('Offline tests only'))
            block.start(); self.addCleanup(block.stop)
        self.saved = (staged.StagedFailureClassifier, conversation_scope.resolve_information_need)
        self.addCleanup(self.restore)

    def restore(self):
        staged.StagedFailureClassifier, conversation_scope.resolve_information_need = self.saved

    def test_core_rule_replaces_carry_forward_rule(self):
        c = build_mtrag_case_input(row())
        runner = Replies([with_background(c, [])])
        record, _ = rc.resolve_information_need(runner, c, 1)
        prompt = runner.requests[0]['prompt']
        self.assertIn(rc.RESOLVER_CORE_RULE, prompt)
        self.assertNotIn('A change in requested relationship does not itself erase an inherited setting', prompt)
        self.assertIn('background', runner.requests[0]['response_schema']['schema']['properties'])
        self.assertEqual(record['policy'], rc.POLICY)
        self.assertEqual(record['status'], 'resolved')

    def test_background_is_kept_out_of_later_stages(self):
        c = build_mtrag_case_input(row())
        runner = Replies([with_background(c, [{'text': 'Earlier topic', 'history_ref': 'h1'}])])
        record, audit = rc.resolve_information_need(runner, c, 1)
        self.assertNotIn('background', record)
        self.assertEqual(record['background_count'], 1)
        self.assertEqual(audit[0]['output']['background'][0]['text'], 'Earlier topic')
        c['_classification_context'] = dict(enabled=True, resolution=record)
        self.assertNotIn('Earlier topic', conversation_scope.append_multiturn_context('x', c))

    def test_bad_background_is_rejected(self):
        c = build_mtrag_case_input(row())
        bad = with_background(c, [{'text': 'x', 'history_ref': 'h99'}])
        record, _ = rc.resolve_information_need(Replies([bad]), c, 1)
        self.assertEqual(record['status'], 'incomplete')
        self.assertTrue(record['validation_errors'])

    def test_first_turn_uses_frozen_no_call_path(self):
        r = row(); r.update(turn=1, history=[]); r.pop('conversation', None)
        c = build_mtrag_case_input(r)
        record, audit = rc.resolve_information_need(Replies([]), c, 1)
        self.assertEqual((record['policy'], record['information_need'], audit), (rc.POLICY, c['original_question'], []))

    def test_install_sets_v1_options_and_resolver(self):
        run_mt_v1.install(run_mt_v1.load_config())
        c = build_mtrag_case_input(row())
        runner = V1Runner(c)
        clf = staged.StagedFailureClassifier(runner, multiturn=True, max_passes=1)
        self.assertTrue(clf.unanswerable_shortcut)
        self.assertFalse(clf.chunking_anchor_rule or clf.e7_document_rule)
        result, _ = clf.classify(c)
        self.assertEqual(result['conversation_resolution']['policy'], rc.POLICY)
        self.assertIn(rc.RESOLVER_CORE_RULE, runner.requests[0]['prompt'])

    def test_first_turn_after_install_does_not_recurse(self):
        run_mt_v1.install(run_mt_v1.load_config())
        r = row(); r.update(turn=1, history=[]); r.pop('conversation', None)
        c = build_mtrag_case_input(r)
        record, audit = conversation_scope.resolve_information_need(Replies([]), c, 1)
        self.assertEqual((record['policy'], audit), (rc.POLICY, []))

    def test_frozen_ours_v2_files_unchanged(self):
        # MESEC must not edit the shared engine (it swaps changes in at runtime)
        from error_classification.ESEC import engine_lock
        self.assertEqual(engine_lock.files_changed_since_lock('esec_engine_v2'), [])


if __name__ == '__main__':
    unittest.main()
