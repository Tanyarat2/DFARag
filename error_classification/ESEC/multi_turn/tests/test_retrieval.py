"""mt_v1 retrieval E5/E6 definitions + recorded-query check: offline, synthetic data only."""
import unittest
from unittest.mock import patch

from error_classification.evidence_staged_method.taxonomy import labels
from error_classification.evidence_staged_method.pipeline import staged
from error_classification.evidence_staged_method.evidence import conversation_scope
from error_classification.ESEC.multi_turn import retrieval as rm

FIELD = 'generation_trace.turn.rewritten_query'
rm.install([FIELD])


def case(rewrite='Can I live in the US?', source=FIELD, enabled=True):
    value = {'original_question': 'Should I live in the US?', 'original_rag_answer': 'Yes.',
             'gold_answer': 'Whether you should live in the US depends on taxes and residency rules.',
             'conversation_history': [], 'rewritten_question': rewrite,
             'pipeline_metadata': {'rewritten_question_source': source}}
    if enabled:
        value['_classification_context'] = {'enabled': True,
            'resolution': {'status': 'resolved', 'information_need': 'Whether the user should live in the US'}}
    return value


def fake_frozen(prompt, case):
    context = case.get('_classification_context')
    return prompt + '\nCTX' if isinstance(context, dict) and context.get('enabled') is True else prompt


class RetrievalTests(unittest.TestCase):
    def setUp(self):
        patcher = patch.dict(rm._FROZEN, append_multiturn_context=fake_frozen)
        patcher.start(); self.addCleanup(patcher.stop)

    def test_definitions_replaced(self):
        for module in (labels, staged):
            text = {c.code: c.description for c in module.FAILURE_CATEGORIES}
            self.assertTrue(text['E5'].startswith('E5 Low Relevance (multi-turn)'))
            self.assertIn('The user asked about A, but retrieval focused on B.', text['E6'])
            self.assertIn('unanswerability alone is not a retrieval defect', text['E5'])
            self.assertIn('(E13)', text['E6'])

    def test_query_check_added_to_retrieval_prompt_only(self):
        prompt = conversation_scope.append_multiturn_context('Assess ONLY retrieval. Rest.', case())
        self.assertIn('RECORDED RETRIEVAL QUERY CHECK', prompt)
        self.assertIn('"recorded_retrieval_query": "Can I live in the US?"', prompt)
        self.assertIn('gold_answer', prompt)
        other = conversation_scope.append_multiturn_context('Assess ONLY chunking. Rest.', case())
        self.assertNotIn('RECORDED RETRIEVAL QUERY CHECK', other)

    def test_unverified_query_source_is_not_used(self):
        prompt = conversation_scope.append_multiturn_context('Assess ONLY retrieval. Rest.', case(source='other.field'))
        self.assertNotIn('RECORDED RETRIEVAL QUERY CHECK', prompt)
        prompt = conversation_scope.append_multiturn_context('Assess ONLY retrieval. Rest.', case(rewrite=None))
        self.assertNotIn('RECORDED RETRIEVAL QUERY CHECK', prompt)

    def test_single_turn_prompt_unchanged(self):
        prompt = 'Assess ONLY retrieval. Rest.'
        self.assertEqual(conversation_scope.append_multiturn_context(prompt, case(enabled=False)), prompt)

    def test_packet_uses_resolved_need(self):
        packet = rm.query_check_packet(case())
        self.assertEqual(packet['resolved_information_need'], 'Whether the user should live in the US')
        self.assertEqual(packet['query_source_field'], FIELD)


if __name__ == '__main__':
    unittest.main()
