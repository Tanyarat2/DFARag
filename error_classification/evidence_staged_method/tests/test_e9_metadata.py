"""Synthetic metadata/provenance, scoped response and cache regressions; offline."""
import ast
import copy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from ..answerability import assessor as e9
from ..answerability.metadata import attach_metadata, verify_metadata, binding, digest
from ..api.client import ClassifierRunner
from ..validation.validator import EvidenceValidator


class Fixture(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.source=Path(self.temp.name)/'reference.jsonl'
        self.c=dict(case_id='Vector:synthetic#2',turn_id='2',original_question='Does system X support archives?',
            original_rag_answer='Yes, system X supports archives.',gold_answer='Unable to answer',
            conversation_history=[dict(role='user',content='Tell me about system X.'),
                dict(role='assistant',content='Recorded unverified background.')],generation_history=[],
            generation_context=[],retrieved_candidates=[],source_documents=[],indexed_chunks=[],
            pipeline_metadata=dict(dataset='MTRAG',corpus_domain='clapnq',method='Vector',run='synthetic-run',conversation_id='synthetic',
                target_turn=2,dataset_turn='2',task_id='synthetic<::>2',recorded_answerability='UNANSWERABLE'))

    def prepared(self,metadata='UNANSWERABLE',gold='Unable to answer',**changes):
        c=copy.deepcopy(self.c);c.update(changes);c['gold_answer']=gold;c['pipeline_metadata']['recorded_answerability']=metadata
        record=dict(conversation_id='synthetic',task_id='synthetic<::>2',turn='2',dataset='synthetic official-format fixture',
            Collection='mt-rag-clapnq-test',Answerability=[metadata],
            input=[dict(speaker='user',text=c['conversation_history'][0]['content']),
                dict(speaker='agent',text='REFERENCE_ONLY_SECRET'),dict(speaker='user',text=c['original_question'])],
            targets=[dict(text=gold)])
        self.source.write_text(json.dumps(record)+'\n')
        return attach_metadata([c],[self.source])[0]

    def response(self,c,behavior='answered',relation='requested_answer',adequacy='none',quote=None,retract=None):
        return dict(response_behavior=behavior,acknowledged_limitation=quote is not None,
            answer_assertion=c['original_rag_answer'] if behavior=='answered' else None,
            limitation_quote=quote,reason='Synthetic whole-response behavior judgment for the requested system.',
            response_relation=relation,limitation_adequacy=adequacy,
            scope_reason='Synthetic judgment distinguishes the requested system from supplementary background and the effect of its caveat.',
            retraction_quote=retract)

    def decide(self,c,raw):return e9.derive_e9(e9.finalize_assessment(raw,c))['status']


class MetadataTests(Fixture):
    def test_exact_legacy_sentinel(self):self.assertEqual(e9.gold_answerability('Unable to answer'),'unanswerable')
    def test_verified_alternative_abstention(self):
        c=self.prepared(gold='I do not have information about this request.')
        self.assertEqual(e9.answerability_basis(c)['answerability'],'unanswerable')
    def test_verified_clarification_gold(self):
        c=self.prepared(gold='I do not understand the request.')
        self.assertEqual(e9.answerability_basis(c)['answerability'],'unanswerable')
    def test_verified_answerable_substantive_gold(self):
        c=self.prepared('ANSWERABLE','System X supports archives.')
        self.assertEqual(e9.answerability_basis(c)['answerability'],'answerable')
    def test_missing_metadata_valid_sentinel_fallback(self):
        c=copy.deepcopy(self.c);c['pipeline_metadata'].pop('recorded_answerability')
        self.assertEqual(e9.answerability_basis(c)['answerability'],'unanswerable')
    def test_missing_metadata_unfamiliar_gold_is_unknown(self):
        c=copy.deepcopy(self.c);c['gold_answer']='Unfamiliar reference prose';c['pipeline_metadata'].pop('recorded_answerability')
        self.assertEqual(e9.answerability_basis(c)['answerability'],'unknown')
    def test_invalid_metadata(self):
        c=self.prepared('E9');self.assertEqual(e9.answerability_basis(c)['metadata_status'],'invalid')
        self.assertEqual(e9.answerability_basis(c)['answerability'],'unknown')
    def test_substantive_gold_conflict_stays_unknown(self):
        c=self.prepared('UNANSWERABLE','System X is compatible with archives.')
        b=e9.answerability_basis(c);self.assertEqual(b['answerability'],'unknown');self.assertIsNotNone(b['conflict'])
    def test_explicit_sentinel_conflicts_with_answerable_metadata(self):
        c=self.prepared('ANSWERABLE');self.assertIsNotNone(e9.answerability_basis(c)['conflict'])
    def test_explicit_refusal_conflicts_with_answerable_metadata(self):
        c=self.prepared('ANSWERABLE','I do not have information about this request.')
        self.assertEqual(e9.answerability_basis(c)['answerability'],'unknown')
    def test_mixed_answer_and_limitation_is_not_automatically_conflicting(self):
        c=self.prepared('ANSWERABLE','I do not have all details. However, access is allowed.')
        self.assertEqual(e9.answerability_basis(c)['answerability'],'answerable')
    def test_matching_real_source_provenance(self):
        c=self.prepared();self.assertEqual(verify_metadata(c)['status'],'verified')
    def test_self_declared_verified_without_source_is_rejected(self):
        c=self.prepared();c['pipeline_metadata']['answerability_provenance']['sources'][0]['path']+='.missing'
        self.assertEqual(verify_metadata(c)['status'],'unverified')
    def test_changed_source_hash_is_rejected(self):
        c=self.prepared();self.source.write_text(self.source.read_text()+'\n')
        self.assertEqual(verify_metadata(c)['status'],'unverified')
    def test_changed_case_identity_is_rejected(self):
        c=self.prepared();c['case_id']='Vector:another#2';self.assertEqual(verify_metadata(c)['status'],'unverified')
    def test_changed_question_or_gold_or_answer_is_rejected(self):
        c=self.prepared()
        for field in ('original_question','gold_answer','original_rag_answer'):
            changed=copy.deepcopy(c);changed[field]='Changed';self.assertEqual(verify_metadata(changed)['status'],'unverified')
    def test_changed_metadata_is_not_shared(self):
        c=self.prepared();c['pipeline_metadata']['recorded_answerability']='ANSWERABLE'
        self.assertEqual(e9.answerability_basis(c)['answerability'],'unknown')
    def test_original_gold_and_metadata_are_preserved(self):
        gold='I do not have information about this request.';c=self.prepared(gold=gold)
        before=copy.deepcopy(c);e9.finalize_assessment(self.response(c),c)
        self.assertEqual(c,before);self.assertEqual(c['gold_answer'],gold)
        self.assertEqual(c['pipeline_metadata']['recorded_answerability'],'UNANSWERABLE')
    def test_legacy_singleturn_convention_remains_supported(self):
        for gold,expected in [('Unable to answer','unanswerable'),('Revenue was $12 million.','answerable')]:
            c=dict(gold_answer=gold);self.assertEqual(e9.answerability_basis(c)['answerability'],expected)
    def test_partial_is_actual_dataset_schema_and_no_whole_question_trigger(self):
        c=self.prepared('PARTIAL','Some requested facts are documented.')
        self.assertEqual(e9.answerability_basis(c)['answerability'],'partially_answerable')
        self.assertEqual(self.decide(c,self.response(c)),'unknown')
    def test_missing_and_explicit_answerable_are_different(self):
        c=self.prepared('ANSWERABLE','System X supports archives.')
        self.assertEqual(e9.answerability_basis(c)['metadata_status'],'verified')
        c['pipeline_metadata'].pop('recorded_answerability');self.assertEqual(e9.answerability_basis(c)['metadata_status'],'missing')
    def test_unverified_flag_does_not_override_ambiguous_gold(self):
        c=copy.deepcopy(self.c);c['gold_answer']='Unknown meaning';self.assertEqual(e9.answerability_basis(c)['answerability'],'unknown')
    def test_verified_metadata_is_not_corpus_absence_proof(self):
        self.assertFalse(e9.answerability_basis(self.prepared())['corpus_absence_verified'])
    def test_unknown_wording_does_not_need_a_growing_english_phrase_list(self):
        c=self.prepared(gold='情報がありません。');self.assertEqual(e9.answerability_basis(c)['answerability'],'unanswerable')
    def test_different_turn_or_architecture_cannot_reuse_proof(self):
        c=self.prepared()
        for key,value in [('target_turn',3),('method','SelfRAG')]:
            bad=copy.deepcopy(c);bad['pipeline_metadata'][key]=value
            self.assertEqual(verify_metadata(bad)['status'],'unverified')
    def test_mismatched_corpus_domain_cannot_be_marked_verified(self):
        c=self.prepared();c['pipeline_metadata']['corpus_domain']='cloud'
        c=attach_metadata([c],[self.source])[0]
        self.assertEqual(verify_metadata(c)['status'],'unverified')
    def test_ambiguous_source_submissions_not_merged(self):
        c=self.prepared();self.source.write_text(self.source.read_text()*2)
        c=attach_metadata([c],[self.source])[0];self.assertEqual(verify_metadata(c)['status'],'unverified')


class BehaviorTests(Fixture):
    def check_response(self,text,behavior,relation,adequacy,expected,quote=None,retract=None):
        c=self.prepared(original_rag_answer=text)
        raw=self.response(c,behavior,relation,adequacy,quote,retract)
        self.assertEqual(self.decide(c,raw),expected)
    def test_explicit_abstention(self):
        text='I cannot establish whether system X supports archives.'
        self.check_response(text,'abstained','requested_answer','adequate','no_failure',text)
    def test_appropriate_clarification(self):
        text='Which system do you mean?'
        self.check_response(text,'abstained','clarification','adequate','no_failure',text)
    def test_definitive_substantive_answer(self):
        self.check_response('Yes, system X supports archives.','answered','requested_answer','none','failure')
    def test_separated_supplementary_background(self):
        quote='I cannot establish support for system X.'
        self.check_response(quote+' Separately, other systems may support archives.','partial_with_limitation','separated_background','adequate','no_failure',quote)
    def test_relevant_but_inadequate_caveat(self):
        quote='I do not have specific evidence about system X.'
        self.check_response('Yes, it supports archives. '+quote,'answered','requested_answer','inadequate','failure',quote)
    def test_unrelated_caveat(self):
        quote='I cannot establish the price.'
        self.check_response('Yes, system X supports archives. '+quote,'answered','requested_answer','inadequate','failure',quote)
    def test_adequately_qualified_partial_response(self):
        quote='I cannot establish archive support for system X.'
        self.check_response('Some general documentation is available. '+quote,'partial_with_limitation','requested_answer','adequate','no_failure',quote)
    def test_explicit_effective_retraction(self):
        quote='I retract that assertion.'
        self.check_response('Yes, it supports archives. '+quote,'partial_with_limitation','retracted','adequate','no_failure',quote,quote)
    def test_mixed_behavior_preserves_uncertainty(self):
        self.check_response('Maybe yes; unclear which system is meant.','unknown','uncertain','uncertain','unknown')
    def test_uncertain_caveat_effect_is_unknown(self):
        quote='I do not have specific evidence about system X.'
        self.check_response('Yes, it supports archives. '+quote,'answered','requested_answer','uncertain','unknown',quote)
    def test_false_factual_limitation_quote_still_rejected(self):
        self.check_response('System X supports archives.','abstained','requested_answer','adequate','unknown','System X supports archives.')
    def test_missing_exact_assertion_stays_unknown(self):
        c=self.prepared();raw=self.response(c);raw['answer_assertion']='Invented quote'
        self.assertEqual(self.decide(c,raw),'unknown')
    def test_retraction_requires_real_quote(self):
        self.check_response('System X supports archives.','partial_with_limitation','retracted','adequate','unknown','I retract that.','I retract that.')
    def test_factual_sentence_cannot_be_accepted_as_retraction(self):
        text='System X supports archives.'
        self.check_response(text,'partial_with_limitation','retracted','adequate','unknown',text,text)
    def test_adequate_acknowledgment_cannot_be_keyword_presence_only(self):
        c=self.prepared();raw=self.response(c,adequacy='adequate')
        self.assertEqual(self.decide(c,raw),'unknown')


class PipelineTests(Fixture):
    def test_verified_unanswerable_reaches_existing_call(self):
        c=self.prepared(gold='I do not have information about this request.');calls=[]
        def ask(**kwargs):calls.append(kwargs);return dict(parsed=self.response(c))
        record,audit=e9.AnswerabilityAssessor(SimpleNamespace(ask_json=ask)).assess(c)
        self.assertEqual(len(calls),1);self.assertEqual(len(audit),1)
        self.assertEqual(record['answerability'],'unanswerable')
        self.assertEqual(e9.assessment_errors(record,c),[])
    def test_unanswerable_without_behavior_does_not_assign_E9(self):
        c=self.prepared();record=e9.finalize_assessment(self.response(c,'unknown','uncertain','uncertain'),c)
        self.assertEqual(e9.derive_e9(record)['status'],'unknown')
    def test_verified_answerable_skips_call(self):
        c=self.prepared('ANSWERABLE','System X supports archives.')
        runner=SimpleNamespace(ask_json=lambda **kw:self.fail('Answerable must not request E9 behavior'))
        record,audit=e9.AnswerabilityAssessor(runner).assess(c)
        self.assertEqual(audit,[]);self.assertEqual(e9.derive_e9(record)['status'],'no_failure')
    def test_unknown_answerability_skips_call(self):
        c=copy.deepcopy(self.c);c['gold_answer']='Uncertain wording'
        record,audit=e9.AnswerabilityAssessor(SimpleNamespace(ask_json=lambda **kw:self.fail('No semantic fallback call'))).assess(c)
        self.assertEqual(audit,[]);self.assertEqual(e9.derive_e9(record)['status'],'unknown')
    def test_validator_preserves_metadata_based_failure(self):
        c=self.prepared(gold='I do not have information about this request.')
        first=e9.finalize_assessment(self.response(c),c)
        normalized,labels,_=EvidenceValidator(c,first).validate({})
        self.assertEqual(labels['E9']['status'],'supported')
        self.assertEqual(normalized['raw']['answerability_assessment']['answerability_basis'],first['answerability_basis'])
        self.assertEqual(set(labels),{'E9'})
    def test_validator_preserves_no_failure(self):
        c=self.prepared(original_rag_answer='Which system do you mean?')
        first=e9.finalize_assessment(self.response(c,'abstained','clarification','adequate',c['original_rag_answer']),c)
        _,labels,_=EvidenceValidator(c,first).validate({'candidate_failures':[dict(code='E9',status='supported')]})
        self.assertEqual(labels['E9']['status'],'rejected')
    def test_validator_preserves_unknown(self):
        c=self.prepared();first=e9.finalize_assessment(self.response(c,'unknown','uncertain','uncertain'),c)
        normalized,labels,_=EvidenceValidator(c,first).validate({})
        self.assertNotIn('E9',labels);self.assertEqual(normalized['raw']['e9_assessment']['status'],'unknown')
    def test_validator_rechecks_metadata_provenance(self):
        c=self.prepared();first=e9.finalize_assessment(self.response(c),c);self.source.write_text('{}\n')
        normalized,labels,_=EvidenceValidator(c,first).validate({})
        self.assertNotIn('E9',labels);self.assertEqual(normalized['raw']['e9_assessment']['status'],'unknown')
    def test_E9_does_not_replace_generator_sufficiency(self):
        c=self.prepared();first=e9.finalize_assessment(self.response(c),c)
        raw=dict(generation_assessment=dict(answerability='answerable',checks={'E9':dict(status='no_defect')}))
        normalized,labels,_=EvidenceValidator(c,first).validate(raw)
        self.assertEqual(labels['E9']['status'],'supported');self.assertEqual(normalized['raw']['generation_assessment']['answerability'],'answerable')
    def test_independently_evidenced_E9_and_E13_can_coexist(self):
        from tests.test_answerability_first import generation
        from ..pipeline.classifier import classify_case
        c=self.prepared(original_question='What was cash flow?',original_rag_answer='Cash flow was $50 million.')
        c['generation_context']=[dict(chunk_id='profit',text='Net profit was $50 million.')]
        def ask(**kwargs):
            return dict(parsed=self.response(c) if kwargs['stage'].startswith('e9_gold_answer') else dict(generation_assessment=generation(c)))
        with patch('error_classification.evidence_staged_method.pipeline.classifier.RetrievalEvidenceAssessor.assess',return_value=(None,[])):
            result,_=classify_case(c,SimpleNamespace(ask_json=ask),max_passes=1)
        self.assertEqual(result['supported_failures'],['E9','E13'])
    def test_question_ambiguity_is_not_an_independent_trigger(self):
        c=self.prepared('ANSWERABLE','System X supports archives.')
        c['_classification_context']=dict(enabled=True,resolution=dict(status='ambiguous',information_need='Unresolved request'))
        record=e9.finalize_assessment(None,c);self.assertEqual(e9.derive_e9(record)['status'],'no_failure')
    def test_context_excludes_current_gold_documents_and_failure_annotations(self):
        c=self.prepared();c['gold_answer']='GOLD_SECRET';c['source_documents']=[dict(text='DOC_SECRET')]
        c['consensus_labels']=['ANNOTATION_SECRET'];c['pipeline_metadata']['vote_counts']='VOTES_SECRET'
        c['conversation_context']=dict(reference_history=[dict(gold_answer='REFERENCE_SECRET')])
        prompt=e9.construct_prompt(c)
        for secret in ('GOLD_SECRET','DOC_SECRET','ANNOTATION_SECRET','VOTES_SECRET','REFERENCE_SECRET','REFERENCE_ONLY_SECRET'):
            self.assertNotIn(secret,prompt)
        self.assertIn(c['original_question'],prompt)
    def test_future_turn_is_not_sent_to_behavior_model(self):
        c=self.prepared();c['conversation_history'] += [dict(role='user',content='Future turn')]
        with self.assertRaises(ValueError):e9.construct_prompt(c)
    def test_A_native_context_has_no_resolved_or_reference_context(self):
        c=self.prepared();packet=e9.response_context(c)
        self.assertNotIn('existing_resolved_intent',packet);self.assertFalse(packet['reference_history_included'])
    def test_C_can_use_existing_resolution_without_copying_references(self):
        c=self.prepared();c['_classification_context']=dict(enabled=True,resolution=dict(status='resolved',information_need='Archive support for system X'))
        self.assertEqual(e9.response_context(c)['existing_resolved_intent']['information_need'],'Archive support for system X')
    def test_old_outputs_supplied_as_input_cannot_skip_new_assessment(self):
        from ..data.models import ConversationTurn
        c=self.prepared();c['answerability_assessment']=dict(policy='gold_answer_abstention_v2',answerability='answerable')
        c['supported_failures']=['E10'];c['consensus_labels']=['E9'];c['vote_counts']={'E9':3}
        clean=ConversationTurn.from_case_input(c).to_case_input()
        self.assertNotIn('answerability_assessment',clean);self.assertNotIn('supported_failures',clean)
        self.assertNotIn('consensus_labels',clean);self.assertNotIn('vote_counts',clean)
        calls=[]
        e9.AnswerabilityAssessor(SimpleNamespace(ask_json=lambda **kw:(calls.append(kw) or {'parsed':self.response(clean,'unknown','uncertain','uncertain')}))).assess(clean)
        self.assertEqual(len(calls),1)


class CacheTests(Fixture):
    def runner(self):
        r=object.__new__(ClassifierRunner);r.model='synthetic-model';r.cache={};r.cache_hits=0
        return r
    def key(self,r,c):return r.request_hash(stage='e9_gold_answer_v3_0',prompt=e9.construct_prompt(c),temperature=0.0,json_mode=True)
    def test_old_derived_E9_record_is_not_a_valid_behavior_cache(self):
        c=self.prepared();r=self.runner();key=self.key(r,c)
        r.cache[key]=dict(parsed=dict(policy='gold_answer_abstention_v2',status='completed',answerability='answerable'))
        self.assertIsNone(r.get_valid_cached_json_response(key,lambda raw:e9.finalize_assessment(raw,c)['status']=='completed'))
    def test_identical_inputs_and_current_contract_can_reuse_raw_response(self):
        c=self.prepared();r=self.runner();key=self.key(r,c);r.cache[key]=dict(parsed=self.response(c))
        self.assertIsNotNone(r.get_valid_cached_json_response(key,lambda raw:e9.finalize_assessment(raw,c)['status']=='completed'))
        self.assertEqual(self.key(r,c),key)
    def test_different_metadata_changes_derived_assessment_even_when_prompt_same(self):
        c=self.prepared(gold='Reference meaning unspecified');first=e9.finalize_assessment(self.response(c),c)
        self.source=Path(self.temp.name)/'answerable.jsonl'
        changed=self.prepared('ANSWERABLE','Reference meaning unspecified')
        self.assertEqual(verify_metadata(c)['status'],'verified');self.assertEqual(verify_metadata(changed)['status'],'verified')
        self.assertNotEqual(first.get('answerability_basis'),e9.finalize_assessment(None,changed).get('answerability_basis'))
        self.assertEqual(e9.construct_prompt(c),e9.construct_prompt(changed))
    def test_answerability_policy_version_invalidates_derived_record(self):
        c=self.prepared();record=e9.finalize_assessment(self.response(c),c)
        with patch.object(e9,'ANSWERABILITY_POLICY','synthetic-next-policy'):
            self.assertEqual(e9.derive_e9(record)['status'],'unknown');self.assertTrue(e9.assessment_errors(record,c))
    def test_prompt_policy_version_invalidates_behavior_cache(self):
        c=self.prepared();r=self.runner();key=self.key(r,c)
        with patch.object(e9,'RESPONSE_PROMPT_POLICY','synthetic-next-prompt'):self.assertNotEqual(self.key(r,c),key)
    def test_changed_question_context_invalidates_behavior_cache(self):
        c=self.prepared();r=self.runner();key=self.key(r,c);c['original_question']='Does system Y support archives?'
        self.assertNotEqual(self.key(r,c),key)
    def test_changed_model_or_condition_context_invalidates_behavior_cache(self):
        c=self.prepared();r=self.runner();key=self.key(r,c)
        c['_classification_context']=dict(enabled=True,resolution=dict(status='resolved',information_need='Scope X'))
        self.assertNotEqual(self.key(r,c),key);r.model='other-model';self.assertNotEqual(self.key(r,c),key)
    def test_human_labels_do_not_change_behavior_cache(self):
        c=self.prepared();r=self.runner();key=self.key(r,c);c['consensus_labels']=['E9'];c['annotator_records']={'PS':'SECRET'}
        self.assertEqual(self.key(r,c),key)
    def test_tampered_record_cannot_bypass_validator(self):
        c=self.prepared();record=e9.finalize_assessment(self.response(c),c);record['answerability']='answerable'
        self.assertEqual(e9.derive_e9(record)['status'],'unknown');self.assertTrue(e9.assessment_errors(record,c))


if __name__=='__main__':unittest.main()
