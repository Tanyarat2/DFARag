"""Offline behavioral tests; fake model callbacks and no API client/GPU."""
from pathlib import Path
import copy
import json
import sys
import tempfile
import unittest

HERE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(HERE/'runtime'));sys.path.insert(0,str(HERE))
from Question_generation.B2.dynamic_followup_q import run_dynamic_method
from Question_generation.B2.live_pilot import case_done
from failure_classification.errorclassification.evidence.citation_catalog import resolve_reference_id,reference_catalog
from failure_classification.errorclassification.evidence.document_bounds import coverage,reranking,POLICY
from failure_classification.errorclassification.evidence.assessment import generation_evidence_catalog,normalize_evidence_response
from failure_classification.errorclassification.validation.validator import EvidenceValidator

EMPTY=json.dumps({'claim_verification_questions':[],'missing_information_questions':[]})
def question(text='What product, if documented, uses version6.15.0?'):
    return json.dumps({'claim_verification_questions':[],'missing_information_questions':[text]})
def review(payload):return {'accepted':True,'stop':False,'reason':'One neutral original-turn target.','factual_target':payload['candidate']['question']}
ROW={'query_id':'example','question':'How does version6.15.0 differ from6.14.0?',
    'original_rag_answer':'No information.','conversation_history':[{'role':'user','content':'The current goal is the product comparison.'}]}

class PreparationTests(unittest.TestCase):
    def test_execution_preserves_virtual_environment_symlink(self):
        from prepare import execution_interpreter
        with tempfile.TemporaryDirectory() as directory:
            selected=Path(directory)/'venv with spaces'/'bin'/'python'
            selected.parent.mkdir(parents=True);selected.symlink_to(sys.executable)
            self.assertEqual(execution_interpreter(selected),selected)
            self.assertNotEqual(execution_interpreter(selected),selected.resolve())

class MinimumQuestionTests(unittest.TestCase):
    def test_three_empty_drafts_fail_instead_of_complete(self):
        calls=[]
        with tempfile.TemporaryDirectory() as directory:
            def generate(prompt):calls.append(prompt);return EMPTY
            records=run_dynamic_method([ROW],generate,lambda q:self.fail('No accepted question'),directory,review_question=review,max_questions=6)
            r=records[0]
            self.assertEqual(len(calls),3);self.assertEqual(r['status'],'generation_failed')
            self.assertFalse(r['interview_complete']);self.assertFalse(case_done(Path(directory)))
            self.assertEqual(r['termination_reason'],'minimum_answered_probes_not_met')
            self.assertEqual(len(r['draft_attempts']),3)

    def test_empty_then_repaired_question_then_stop_is_valid(self):
        output=iter([EMPTY,question(),EMPTY]);asked=[];prompts=[]
        with tempfile.TemporaryDirectory() as directory:
            def generate(prompt):prompts.append(prompt);return next(output)
            r=run_dynamic_method([ROW],generate,lambda q:asked.append(q) or 'ProductA.',directory,review_question=review,max_questions=6)[0]
            self.assertTrue(case_done(Path(directory)));self.assertEqual(r['answered_probe_count'],1)
            self.assertEqual(len(asked),1);self.assertEqual(r['status'],'complete')
            self.assertIn('current goal',prompts[0]);self.assertIn('minimum',prompts[1].lower())

    def test_two_rejections_then_empty_cannot_silently_succeed(self):
        output=iter([question('What product and all changes?'),question('Which shared product?'),EMPTY])
        with tempfile.TemporaryDirectory() as directory:
            def reject(payload):return {'accepted':False,'stop':False,'reason':'Repair one neutral target.','factual_target':'Product identity'}
            r=run_dynamic_method([ROW],lambda p:next(output),lambda q:self.fail('Rejected drafts cannot reach RAG'),directory,review_question=reject,max_questions=6)[0]
            self.assertEqual(r['status'],'generation_failed');self.assertEqual(len(r['review_decisions']),2)
            self.assertEqual(len(r['draft_attempts']),3)

    def test_failed_zero_probe_checkpoint_resumes_without_reusing_complete(self):
        with tempfile.TemporaryDirectory() as directory:
            run_dynamic_method([ROW],lambda p:EMPTY,lambda q:'unused',directory,review_question=review,max_questions=6)
            output=iter([question(),EMPTY])
            r=run_dynamic_method([ROW],lambda p:next(output),lambda q:'ProductA.',directory,review_question=review,max_questions=6)[0]
            self.assertTrue(case_done(Path(directory)));self.assertEqual(len(r['partial_attempts']),1)

    def test_reviewer_stop_before_first_answer_is_retried_and_failed(self):
        with tempfile.TemporaryDirectory() as directory:
            def stop(payload):return {'accepted':False,'stop':True,'reason':'No more questions.','factual_target':'Unresolved original need'}
            r=run_dynamic_method([ROW],lambda p:question(),lambda q:self.fail('Invalid stop'),directory,review_question=stop,max_questions=6)[0]
            self.assertEqual(r['status'],'generation_failed')

    def test_empty_rag_response_stays_pending_not_complete(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError,'nonempty response'):
                run_dynamic_method([ROW],lambda p:question(),lambda q:'',directory,review_question=review,max_questions=6)
            r=json.loads(Path(directory,'diagnostic_results.json').read_text())[0]
            self.assertNotEqual(r['status'],'complete');self.assertIn('pending_question',r)

    def test_network_error_is_not_reinterpreted_as_no_questions(self):
        with tempfile.TemporaryDirectory() as directory:
            def unavailable(prompt):raise ConnectionError('unavailable')
            with self.assertRaises(ConnectionError):run_dynamic_method([ROW],unavailable,lambda q:'unused',directory)

    def test_six_question_ceiling_counts_only_accepted_answers(self):
        number=iter(range(6));asked=[]
        with tempfile.TemporaryDirectory() as directory:
            r=run_dynamic_method([ROW],lambda p:question(f'Which necessary component {next(number)} is documented?'),
                lambda q:asked.append(q) or 'Saved answer.',directory,review_question=review,max_questions=6)[0]
            self.assertEqual(len(asked),6);self.assertEqual(r['answered_probe_count'],6)
            self.assertEqual(r['termination_reason'],'question_budget_exhausted');self.assertTrue(case_done(Path(directory)))

    def test_exhausted_drafts_after_one_answer_remain_partial(self):
        output=iter([question(),'invalid JSON','invalid JSON','invalid JSON'])
        with tempfile.TemporaryDirectory() as directory:
            r=run_dynamic_method([ROW],lambda p:next(output),lambda q:'Saved answer.',directory,review_question=review,max_questions=6)[0]
            self.assertEqual(r['answered_probe_count'],1);self.assertEqual(r['status'],'partial')
            self.assertFalse(case_done(Path(directory)));self.assertFalse(r['interview_complete'])

    def test_policy_change_rejects_cache_before_generation(self):
        with tempfile.TemporaryDirectory() as directory:
            run_dynamic_method([ROW],lambda p:question(),lambda q:'ProductA.',directory,review_question=review,max_questions=1)
            with self.assertRaises(ValueError):
                run_dynamic_method([ROW],lambda p:self.fail('Policy mismatch must be preflighted'),lambda q:'unused',directory,review_question=review,max_questions=6)

def passage(pid,certain,possible=None):
    return {'chunk_id':pid,'text':'saved source','document_identity_bounds':{
        'verified':True,'certain_doc_ids':certain,'possible_doc_ids':certain if possible is None else possible,
        'upper_bound_complete':True}}
def case(gold,retrieved,context):
    return {'gold_source_documents':[{'doc_id':d} for d in gold],
        'retrieved_candidates':retrieved,'generation_context':context,
        'pipeline_metadata':{'document_membership_enrichment':{'policy':POLICY,'reference_passages_verified':True}},
        'trace_status':{'retrieved_candidates':'complete original top20','generation_context':'complete ordered original5'}}

class DocumentBoundsTests(unittest.TestCase):
    def test_c33_style_summary_uncertainty_does_not_erase_provable_failure(self):
        c=case(['A','B','C'],[passage('a',['A']),passage('b',['B']),passage('summary',[],['A','X'])],
            [passage('x',['X']),passage('y',['Y']),passage('z',['Z']),passage('summary',[],['A','X']),passage('w',['W'])])
        e4=coverage(c);m=reranking(c)
        self.assertTrue(e4['e4_failure']);self.assertEqual(e4['missing_document_ids'],['C'])
        self.assertEqual(m['lost_fraction_bounds'],[.5,1.0]);self.assertTrue(m['e7_failure']);self.assertTrue(m['e8_failure'])
        self.assertIsNone(m['lost_fraction'])

    def test_threshold_straddling_summary_stays_unknown(self):
        c=case(['A','B'],[passage('a',['A']),passage('b',['B'])],
            [passage('summary',[],['A','B']),passage('x',['X']),passage('y',['Y']),passage('z',['Z']),passage('w',['W'])])
        m=reranking(c);self.assertIsNone(m['e7_failure']);self.assertIsNone(m['e8_failure'])

    def test_exact_fifty_percent_loss_and_duplicate_documents(self):
        c=case(['A','B'],[passage('a',['A']),passage('b',['B'])],
            [passage('a',['A']),passage('a2',['A']),passage('x',['X']),passage('y',['Y']),passage('z',['Z'])])
        m=reranking(c);self.assertEqual(m['lost_fraction'],.5);self.assertTrue(m['e7_failure']);self.assertTrue(m['e8_failure'])

    def test_single_gold_document_keeps_existing_e8_threshold(self):
        c=case(['A'],[passage('a',['A'])],[passage('a',['A'])]+[passage(str(i),['X']) for i in range(4)])
        self.assertTrue(reranking(c)['e8_failure'])

    def test_missing_references_or_partial_trace_cannot_prove_absence(self):
        c=case([],[],[]);self.assertIsNone(coverage(c)['e4_failure'])
        c=case(['A'],[passage('x',['X'])],[]);c['trace_status']['retrieved_candidates']='partial'
        self.assertIsNone(coverage(c)['e4_failure']);self.assertIsNone(reranking(c)['e7_failure'])

    def test_bounds_never_assert_a_threshold_contradicted_by_a_possible_world(self):
        from itertools import product
        universe={'A','B','C'}
        subsets=[{d for d,yes in zip(sorted(universe),bits) if yes} for bits in product([False,True],repeat=3)]
        intervals=[(lo,hi) for lo in subsets for hi in subsets if lo<=hi]
        worlds=0
        for rl,ru in intervals:
            for sl,su in intervals:
                c=case(sorted(universe),[passage('r',sorted(rl),sorted(ru))],
                    [passage('s',sorted(sl),sorted(su))]+[passage(str(i),[]) for i in range(4)])
                m=reranking(c);e4=coverage(c)['e4_failure']
                for r in subsets:
                    if not rl<=r<=ru:continue
                    if e4 is not None:self.assertEqual(e4, bool(universe-r))
                    for selected in subsets:
                        if not sl<=selected<=su or not selected<=r:continue
                        worlds+=1
                        if r and m['e7_failure'] is not None:
                            self.assertEqual(m['e7_failure'],len(r-selected)/len(r)>=.5)
                        if m['e8_failure'] is not None:
                            self.assertEqual(m['e8_failure'],len(r&selected)<2)
        self.assertGreater(worlds,1000)

    def test_chunk_observation_does_not_redefine_document_labels(self):
        c=case(['A','B'],[passage('a1',['A']),passage('b1',['B'])],
            [passage('a2',['A']),passage('b1',['B']),passage('x',['X']),passage('y',['Y']),passage('z',['Z'])])
        c['reference_passages']=[{'chunk_id':'a1'},{'chunk_id':'b1'}]
        m=reranking(c);self.assertFalse(m['e7_failure'])
        self.assertEqual(m['reference_chunk_observations']['lost_reference_chunk_ids'],['a1'])
        self.assertFalse(m['reference_chunk_observations']['assigns_failure_label'])

class CitationTests(unittest.TestCase):
    def setUp(self):
        self.case={'reference_passages':[{'chunk_id':'doc-0-20','doc_id':'doc','text':'Exact supported statement.'}],
            'pipeline_metadata':{'document_membership_enrichment':{'reference_passages_verified':True}}}
        self.citation={'source':'reference_passages','item_id':'doc','quote':'supported statement.',
            'observation':'Original evaluator reference.'}

    def test_unique_exact_span_maps_doc_to_real_passage_id(self):
        resolved,proof=resolve_reference_id(self.citation,self.case)
        self.assertEqual(resolved['item_id'],'doc-0-20');self.assertEqual(resolved['quote'],self.citation['quote']);self.assertIsNotNone(proof)

    def test_ambiguous_or_inexact_quote_is_never_repaired(self):
        self.case['reference_passages'].append({'chunk_id':'doc-20-40','doc_id':'doc','text':'Exact supported statement.'})
        self.assertIsNone(resolve_reference_id(self.citation,self.case)[1])
        self.case['reference_passages'].pop();self.citation['quote']='not supported statement.'
        self.assertIsNone(resolve_reference_id(self.citation,self.case)[1])

    def test_reference_does_not_become_generator_evidence(self):
        self.assertNotIn('reference_1',generation_evidence_catalog(self.case))
        value={'candidate_failures':[{'code':'E4','evidence':['reference_1']}]}
        normalized,paths=normalize_evidence_response(value,self.case)
        citation=normalized['candidate_failures'][0]['evidence'][0]
        self.assertEqual(citation['source'],'reference_passages');self.assertEqual(citation['item_id'],'doc-0-20')
        self.assertTrue(paths)

    def test_unverified_reference_alias_stays_rejected(self):
        self.case['pipeline_metadata']['document_membership_enrichment']['reference_passages_verified']=False
        self.assertEqual(reference_catalog(self.case),{})
        self.assertIsNone(resolve_reference_id(self.citation,self.case)[1])

if __name__=='__main__':unittest.main()
