"""Saved-context B2 collects adaptive Q&A without claiming fresh RAG execution."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from Question_generation.B2 import saved_context as pilot
from Question_generation.B2.dynamic_followup_q import REVIEWER_PROMPT, run_dynamic_method
from Question_generation.B2.model_defaults import DEFAULT_MODEL


def row(cid, turn=1):
    return {'case_id': f'Raptor:{cid}#{turn}', 'id': cid, 'turn': turn, 'method': 'Raptor',
            'question': 'What are revenue, costs and profit?', 'answer': 'A failed answer.',
            'gold': 'SECRET GOLD', 'history': [], 'failure_types': ['SECRET LABEL'],
            'selected_passages': [{'id': 'p1', 'text': 'Revenue is 10. Costs are 6. Profit is 4.'}],
            'contexts': ['Revenue is 10. Costs are 6. Profit is 4.'],
            'retrieval_experiment': {'record': {'candidates': [{'text': 'LATER EXPERIMENT'}]}}}


def fake_client():
    prompts = []
    def create(**request):
        prompt = request['messages'][0]['content']
        prompts.append(prompt)
        if prompt.startswith(pilot.ANSWER_PROMPT):
            payload = json.loads(prompt.split('\nINPUT DATA:\n', 1)[1])
            answer = {'answer': 'The saved passage states revenue 10, costs 6 and profit 4.',
                      'abstained': False, 'evidence': [{'chunk_id': 'p1',
                          'quote': 'Revenue is 10. Costs are 6. Profit is 4.'}]}
            assert len(payload['previous_diagnostic_turns']) <= 2
        elif prompt.startswith(REVIEWER_PROMPT):
            answer = {'accepted': True, 'stop': False,
                      'reason': 'Tests an unmet requested quantity.', 'factual_target': 'A quantity'}
        else:
            previous = json.loads(prompt.split('<previous_diagnostic_turns>\n', 1)[1]
                                  .split('\n</previous_diagnostic_turns>', 1)[0])
            questions = ['What revenue is reported?', 'What costs are reported?', 'What profit is reported?']
            answer = {'claim_verification_questions': [],
                      'missing_information_questions': [questions[len(previous)]]}
        return SimpleNamespace(model=DEFAULT_MODEL,
            usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5, total_tokens=15),
            choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(answer)))])
    create_mock = Mock(side_effect=create)
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create_mock)))
    return client, create_mock, prompts


class SavedContextTests(unittest.TestCase):
    def test_v2_plan_quotes_original_target_and_reaches_reviewer(self):
        from Question_generation.B2.dynamic_followup_q import generate_next_question, read_linked_draft
        plan = {'original_target': {'kind': 'claim', 'quote': 'Emotions cause losses.'},
                'unresolved': 'The last answer could not establish the emotional mechanism.',
                'expected_new_evidence': 'The documented effect of low liquidity.',
                'decision_change': 'Separate a supported execution mechanism from an unsupported behavioral claim.'}
        source = {'answer_turn': 1, 'quote': 'No studies.', 'reason': 'Compare mechanisms.',
                  'diagnostic_plan': plan}
        raw = json.dumps({'claim_verification_questions': ['How does liquidity affect execution?'],
                          'missing_information_questions': [], 'question_source': source})
        reviewer = Mock(return_value={'accepted': True, 'reason': 'A distinct causal mechanism.',
                                     'factual_target': 'Effect on execution.'})
        earlier = [{'category': 'claim_verification_questions', 'question': 'Do emotions cause losses?',
                    'response': 'No studies.'}]
        decisions = []
        generate_next_question([], 'Why do investors lose?', 'Emotions cause losses.', earlier,
            Mock(return_value=raw), review_question=reviewer, review_decisions=decisions,
            trace_evidence={'policy': 'selected_first_v1', 'record_question_source': True,
                            'interview_version': 'v2'})
        self.assertEqual(reviewer.call_args.args[0]['diagnostic_plan'], plan)
        self.assertEqual(decisions[0]['question_source']['diagnostic_plan'], plan)
        with self.assertRaises(ValueError):
            read_linked_draft(raw, ['Different original claim.', 'No studies.'],
                              original_question='Why?', require_plan=True)

    def test_upstream_checks_run_with_zero_probes_and_use_document_ids(self):
        from Question_generation.B2.pilot_turns import export_classifier_case
        case = {'query_id': 'case', 'question': 'What is the cost?', 'original_rag_answer': 'No information.',
                'conversation_history': [], 'generation_context': [
                    {'chunk_id': 'a', 'doc_id': 'D1', 'text': 'Cost 6.'}],
                'pilot_trace': {'retrieved_candidates': [
                    {'chunk_id': 'a', 'doc_id': 'D1', 'text': 'Cost 6.'},
                    {'chunk_id': 'b', 'doc_id': 'D2', 'text': 'Other cost 8.'}],
                    'executed_query': 'cost', 'reranked_ids': ['a', 'b'], 'selected_ids': ['a'],
                    'trace_status': {'retrieved_candidates': 'complete', 'generation_context': 'complete'}}}
        refs = {'gold_source_documents': [{'doc_id': 'D1'}, {'doc_id': 'D2'}]}
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            export_classifier_case(root, case, {'source_method': 'Vector', 'original_turn': 1},
                                   {'turns': []}, refs)
            diagnostics = json.loads((root/'pipeline_diagnostics.json').read_text())
            self.assertEqual(diagnostics['findings']['E4']['status'], 'pass')
            self.assertEqual(diagnostics['findings']['E7']['status'], 'failure')
            self.assertEqual(diagnostics['findings']['E8']['status'], 'unknown')

    def test_linked_pilot_retries_wrong_answer_span_and_saves_source_for_viewer(self):
        from Question_generation.B2.interview_server import case_page
        case = {'query_id': 'example', 'question': 'How much did it cost?',
                'original_rag_answer': 'Only revenue was reported.'}
        selection = {'query_id': 'example', 'source_method': 'Vector',
                     'conversation_number': 'C1', 'original_turn': 2}
        source = {'answer_turn': 0, 'quote': 'Only revenue', 'reason': 'The answer leaves out costs.'}
        def draft(questions, origin):
            return json.dumps({'claim_verification_questions': [], 'missing_information_questions': questions,
                               'question_source': origin})
        planner = Mock(side_effect=[draft(['How much was spent?'], dict(source, quote='Costs were 6')),
                                    draft(['How much was spent?'], source), draft([], None)])
        review = Mock(return_value={'accepted': True, 'reason': 'A distinct gap.', 'factual_target': 'Amount spent.'})
        opts = {'review_question': review, 'trace_evidence_by_id': {
            'example': {'policy': 'selected_first_v1', 'record_question_source': True}}}
        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()):
            root = Path(folder)
            out = root / 'cases/case_001'
            (root / 'inputs.json').write_text(json.dumps([case]))
            (root / 'selection.json').write_text(json.dumps({'selection': [selection]}))
            answerer = Mock(side_effect=[RuntimeError('interrupted'), 'Costs were 6.'])
            with self.assertRaises(RuntimeError):
                run_dynamic_method([case], planner, answerer, out, **opts)
            self.assertIn('<blockquote>Only revenue</blockquote>', case_page(root, 1))
            record = run_dynamic_method([case], planner, answerer, out, **opts)[0]
            self.assertEqual(record['turns'][0]['question_source'], source)
            page = case_page(root, 1)
            self.assertIn('The answer leaves out costs.', page)
            self.assertIn('Costs were 6.', page)
            review.assert_called_once()

    def test_unresolved_reply_opens_upstream_only_for_planning(self):
        from Question_generation.B2.dynamic_followup_q import build_prompt
        trace = {'policy': 'selected_first_v1', 'retrieved_candidates': [{'text': 'DROPPED WITNESS'}]}
        def prompt(previous):
            return build_prompt([], 'What is the cost?', 'No information.', previous,
                                original_context=[], trace_evidence=trace)
        self.assertNotIn('DROPPED WITNESS', prompt([]))
        reply = {'category': 'missing_information_questions', 'question': 'What costs were listed?',
                 'response': 'A figure is given.', 'evidence_verification': {
                     'claims': [{'status': 'supported'}], 'unresolved': []}}
        self.assertNotIn('DROPPED WITNESS', prompt([reply]))
        reply['evidence_verification']['unresolved'] = ['Period of reported costs']
        self.assertIn('DROPPED WITNESS', prompt([reply]))

    def test_selection_counts_conversations_not_rows(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'Raptor.json'
            path.write_text(json.dumps([row('a'), row('a', 2), row('b'), row('c'), row('d')]))
            cases, selection = pilot.select_conversations(path, 3)
        self.assertEqual(len(cases), 4)
        self.assertEqual({s['conversation_id'] for s in selection}, {'a', 'b', 'c'})
        self.assertNotIn('SECRET', json.dumps(cases))
        self.assertNotIn('LATER EXPERIMENT', json.dumps(cases))

    def test_answers_require_exact_evidence_or_explicit_abstention(self):
        docs = [{'chunk_id': 'p', 'text': 'A known fact.'}]
        self.assertTrue(pilot.validate_answer(json.dumps({
            'answer': 'The passages cannot establish that.', 'abstained': True, 'evidence': []}), docs)['abstained'])
        for evidence in ([], [{'chunk_id': 'p', 'quote': 'Invented fact.'}],
                         [{'chunk_id': 'wrong', 'quote': 'A known fact.'}]):
            with self.assertRaises(ValueError):
                pilot.validate_answer(json.dumps({'answer': 'A fact.', 'abstained': False, 'evidence': evidence}), docs)

    def test_full_loop_adapts_and_resumes_without_reasking_successful_probes(self):
        client, create, prompts = fake_client()
        runner = pilot.SavedContextModelRunner(client, DEFAULT_MODEL, DEFAULT_MODEL, DEFAULT_MODEL)
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            root = Path(directory)
            source = root / 'Raptor.json'
            source.write_text(json.dumps([row('a')]))
            cases, _ = pilot.select_conversations(source, 1)
            checkpoint = root / 'out/diagnostic_results.json'
            answerer = pilot.SavedContextAnswerer(cases[0], runner, checkpoint, 'Raptor')
            kwargs = dict(generation_model=DEFAULT_MODEL, review_question=runner.review_question,
                          reviewer_model=DEFAULT_MODEL, model_settings=runner.model_settings,
                          max_questions=3)
            records = run_dynamic_method(cases, runner.generate_text, answerer, checkpoint.parent, **kwargs)
            self.assertEqual(len(records[0]['turns']), 3)
            self.assertEqual(create.call_count, 9)
            for turn in records[0]['turns']:
                self.assertTrue(turn['response'])
                self.assertFalse(turn['rag_trace']['fresh_retrieval'])
                self.assertEqual(turn['rag_trace']['answer_mode'], 'saved_context')
            self.assertIn('The saved passage states revenue', prompts[3])
            self.assertEqual(runner.usage['saved_context_answer']['api_calls'], 3)
            run_dynamic_method(cases, runner.generate_text, answerer, checkpoint.parent, **kwargs)
            self.assertEqual(create.call_count, 9)
        self.assertFalse(any('SECRET' in p or 'LATER EXPERIMENT' in p for p in prompts))

    def test_three_conversation_cli_writes_compact_qa_and_provenance(self):
        client, create, _ = fake_client()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / 'Raptor.json'
            source.write_text(json.dumps([row('a'), row('b'), row('c')]))
            argv = ['saved_context', '--input', str(source), '--output-dir', str(root / 'out'), '--max-questions', '3']
            with patch('sys.argv', argv), patch.dict('os.environ', {'OPENROUTER_API_KEY': 'test'}, clear=True), \
                    patch('openai.OpenAI') as factory, contextlib.redirect_stdout(io.StringIO()):
                factory.return_value.__enter__.return_value = client
                pilot.main()
            summary = json.loads((root / 'out/summary.json').read_text())
            compact = json.loads((root / 'out/qa_results.json').read_text())
            self.assertEqual(summary['selected_conversations'], 3)
            self.assertEqual(summary['completed_probes'], 9)
            self.assertFalse(summary['fresh_retrieval'])
            self.assertEqual(len(compact), 3)
            self.assertEqual(len(compact[0]['failed_turns'][0]['diagnostic_qa']), 3)
            self.assertIn('answer', compact[0]['failed_turns'][0]['diagnostic_qa'][0])
            self.assertEqual(create.call_count, 27)

    def test_dry_run_prepares_inputs_without_fabricated_results(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / 'Raptor.json'
            source.write_text(json.dumps([row('a'), row('b'), row('c')]))
            argv = ['saved_context', '--input', str(source), '--output-dir', str(root / 'out'), '--dry-run']
            with patch('sys.argv', argv), patch.dict('os.environ', {}, clear=True), \
                    patch('openai.OpenAI') as client, contextlib.redirect_stdout(io.StringIO()):
                pilot.main()
            client.assert_not_called()
            self.assertEqual(len(json.loads((root / 'out/inputs.json').read_text())), 3)
            self.assertFalse((root / 'out/qa_results.json').exists())

    def test_prompts_are_domain_agnostic(self):
        from Question_generation.B2.dynamic_followup_q import PILOT_V2_RULES, PILOT_V3_RULES
        from Question_generation.B2.trace_ledger import TRACE_LEDGER_PROMPT
        combined = '\n'.join([pilot.ANSWER_PROMPT, PILOT_V2_RULES, PILOT_V3_RULES, TRACE_LEDGER_PROMPT]).casefold()
        for leak in ('europa', 'contribution elections', 'existing-balance', 'investor-emotion', 'extended-hours', 'low liquidity'):
            self.assertNotIn(leak, combined)

    def test_v3_plan_validates_issue_type_competing_hypotheses_and_empty_first_nudge(self):
        from Question_generation.B2.dynamic_followup_q import generate_next_question, read_linked_draft
        plan = {
            'original_target': {'kind': 'requirement', 'quote': 'Is X livable for residents?'},
            'issue_type': 'abstention',
            'competing_hypotheses': [
                'Selected passages lack any information relevant to the request.',
                'Selected passages contain partial relevant information that the original answer omitted.',
            ],
            'unresolved': 'Whether supplied passages provide any partial evidence relevant to the request.',
            'expected_new_evidence': 'What supplied passages establish about X and what remains undetermined.',
            'decision_change': 'Separates insufficient context from omitted partial support; if passages mention only prior-turn facts, inspect original retrieval/reranking logs.',
        }
        source = {'answer_turn': 0, 'quote': 'I do not have specific information.',
                  'reason': 'Test whether supplied passages support a partial answer.', 'diagnostic_plan': plan}
        empty_raw = json.dumps({'claim_verification_questions': [], 'missing_information_questions': [],
                                'question_source': None})
        good_raw = json.dumps({'claim_verification_questions': [],
                               'missing_information_questions': ['What do the available passages establish about X, and what remains undetermined?'],
                               'question_source': source})
        planner = Mock(side_effect=[empty_raw, good_raw])
        reviewer = Mock(return_value={'accepted': True, 'reason': 'Open discriminative first probe.',
                                      'factual_target': 'Partial evidence about X.'})
        decisions = []
        result = generate_next_question(
            [], 'Is X livable for residents?', 'I do not have specific information.', [],
            planner, review_question=reviewer, review_decisions=decisions,
            trace_evidence={'policy': 'selected_first_v1', 'record_question_source': True, 'interview_version': 'v3'})
        self.assertEqual(planner.call_count, 2)
        self.assertEqual(len(result['missing_information_questions']), 1)
        self.assertEqual(reviewer.call_args.args[0]['interview_version'], 'v3')
        self.assertEqual(decisions[0]['question_source']['diagnostic_plan']['issue_type'], 'abstention')

        bad_plan = dict(plan, competing_hypotheses=['Only one hypothesis'])
        bad_raw = json.dumps({'claim_verification_questions': [],
                              'missing_information_questions': ['What is known about X?'],
                              'question_source': dict(source, diagnostic_plan=bad_plan)})
        with self.assertRaises(ValueError):
            read_linked_draft(bad_raw, ['I do not have specific information.'],
                              original_question='Is X livable for residents?',
                              require_plan=True, plan_version='v3')

    def test_trace_ledger_validates_quotes_repairs_and_exports_to_classifier_and_viewer(self):
        from Question_generation.B2.interview_server import case_page
        from Question_generation.B2.pilot_turns import export_classifier_case
        from Question_generation.B2.trace_ledger import generate_evidence_ledger
        from failure_classification.errorclassification.prompts.constructor import FailurePromptConstructor

        case = {
            'query_id': 'Vector:c1#2', 'question': 'Can residents live on X?',
            'original_rag_answer': 'I do not have specific information.',
            'conversation_history': [{'role': 'user', 'content': 'What is the goal of Mission M?'}],
            'generation_context': [{'chunk_id': 'c4', 'text': 'Mission M studies whether places below the surface of X could support life.'}],
            'pilot_trace': {
                'policy': 'selected_first_v1', 'interview_version': 'v3', 'record_question_source': True,
                'executed_query': 'What is the goal of Mission M?',
                'retrieved_candidates': [
                    {'chunk_id': 'c4', 'title': 'Overview', 'text': 'Mission M studies whether places below the surface of X could support life.'},
                    {'chunk_id': 'c17', 'title': 'Surface', 'text': 'Surface of X has extreme cold and intense radiation.'},
                ],
                'reranked_ids': ['c4', 'c17'], 'selected_ids': ['c4'],
                'trace_status': {'retrieved_candidates': 'complete', 'generation_context': 'complete'},
            },
        }
        record = {
            'query_id': 'Vector:c1#2', 'status': 'complete',
            'turns': [{
                'category': 'missing_information_questions',
                'question': 'What do the passages establish about living on X and what remains undetermined?',
                'response': 'X may support life, so residents can probably live there.',
                'question_source': {
                    'reason': 'Split insufficient context from unused partial evidence.',
                    'answer_turn': 0, 'quote': 'I do not have specific information.',
                    'diagnostic_plan': {
                        'original_target': {'kind': 'requirement', 'quote': 'Can residents live on X?'},
                        'issue_type': 'abstention',
                        'competing_hypotheses': ['No relevant facts in context.', 'Partial relevant facts omitted.'],
                        'unresolved': 'Whether selected context supports any partial answer.',
                        'expected_new_evidence': 'Supported facts vs limits about living on X.',
                        'decision_change': 'Routes to meaning clarification or original trace check.',
                    },
                },
                'rag_trace': {
                    'abstained': False, 'fresh_retrieval': False, 'answer_mode': 'saved_context',
                    'answer_evidence': [{'chunk_id': 'c4', 'quote': 'places below the surface of X could support life.'}],
                },
                'evidence_verification': {
                    'claims': [{'claim': 'Residents can live on X.', 'status': 'insufficient_evidence',
                                'evidence': [], 'explanation': 'Passage discusses subsurface life, not residents.'}],
                    'unresolved': ['Whether surface hazard details were retrieved or dropped.'],
                },
            }],
        }
        bad_ledger = {'facets': [], 'probe_links': [], 'stage_checks': {}}
        good_ledger = {
            'facets': [{
                'facet_id': 'F1', 'issue_type': 'abstention',
                'description': 'Original answer abstained on whether residents can live on X.',
                'original_anchor': {'source': 'original_question', 'quote': 'Can residents live on X?'},
            }],
            'probe_links': [{
                'probe_id': 'probe_1', 'facet_ids': ['F1'],
                'question': record['turns'][0]['question'],
                'rag_answer': record['turns'][0]['response'],
                'verified_passages': [{'chunk_id': 'c4', 'quote': 'places below the surface of X could support life.'}],
                'relation_to_original_answer': 'Selected text covers subsurface life only; the overreach about residents occurred only during follow-up.',
                'follow_up_only_behavior': True,
            }],
            'stage_checks': {
                'Retrieval': {
                    'status': 'supported',
                    'finding': 'Executed retrieval query reverted to Turn 1 goal of Mission M.',
                    'decision_basis': 'Query drift away from the current turn request is observed in original_retrieval_query.',
                    'evidence': [{'source': 'original_retrieval_query', 'item_id': None, 'quote': 'What is the goal of Mission M?'}],
                },
                'Reranking': {
                    'status': 'supported',
                    'finding': 'Candidate c17 describing cold and radiation was dropped below cutoff.',
                    'decision_basis': 'Selected passage c4 does not supply the surface radiation and cold details present in c17.',
                    'evidence': [{'source': 'retrieved_candidates', 'item_id': 'c17', 'quote': 'extreme cold and intense radiation.'}],
                },
                'Generation': {
                    'status': 'ruled_out',
                    'finding': 'Selected context did not establish whether residents can live on X.',
                    'decision_basis': 'Original answer abstained rather than making an unsupported claim.',
                    'evidence': [{'source': 'original_rag_answer', 'item_id': None, 'quote': 'I do not have specific information.'}],
                },
            },
        }
        requester = Mock(side_effect=[json.dumps(bad_ledger), json.dumps(good_ledger)])
        ledger = generate_evidence_ledger(requester, case, record)
        self.assertEqual(requester.call_count, 2)
        self.assertEqual(ledger['stage_checks']['Reranking']['status'], 'supported')
        self.assertFalse(ledger['follow_up_trace_policy']['fresh_retrieval_used'])

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            case_dir = root / 'cases' / 'case_001'
            selection = {'query_id': 'Vector:c1#2', 'source_method': 'Vector',
                         'conversation_number': 'C1', 'original_turn': 2}
            export_classifier_case(case_dir, case, selection, record, {'gold_source_documents': None}, ledger=ledger)
            exported = json.loads((case_dir / 'classification_input.json').read_text(encoding='utf-8'))
            self.assertEqual(exported['diagnostic_evidence_ledger']['schema_version'], 'b2_evidence_ledger_v1')
            self.assertIn('diagnostic_plan', exported['probe_observations'][0])

            b2_prompt = FailurePromptConstructor.construct_prompt(exported, {})
            self.assertIn('B2 DIAGNOSTIC EVIDENCE LEDGER', b2_prompt)
            b0_case = {k: v for k, v in exported.items() if k != 'diagnostic_evidence_ledger'}
            self.assertNotIn('B2 DIAGNOSTIC EVIDENCE LEDGER', FailurePromptConstructor.construct_prompt(b0_case, {}))

            (root / 'inputs.json').write_text(json.dumps([case]), encoding='utf-8')
            (root / 'selection.json').write_text(json.dumps({'selection': [selection]}), encoding='utf-8')
            (case_dir / 'diagnostic_results.json').write_text(json.dumps([record]), encoding='utf-8')
            page = case_page(root, 1)
            self.assertIn('Original 3-Stage Trace Evidence Ledger', page)
            self.assertIn('Competing explanations being separated', page)
            self.assertIn('Follow-up-only behavior', page)

    def test_mesec_wrapper_is_byte_identical_for_b0_and_injects_b2_without_editing_frozen_engine(self):
        from Question_generation.B2.mesec_adapter import (
            attach_b2_diagnostics,
            install_mesec_with_b2,
            load_mesec_case,
            predicted_labels,
        )
        from Question_generation.B2.evaluate_saved_context import evaluate
        from Question_generation.B2.interview_server import case_page
        from error_classification.evidence_staged_method.evidence import conversation_scope

        install_mesec_with_b2()
        mesec_case = load_mesec_case(Path('Failure_data'), 'Vector:2f484ad8f3baf91136f040855892c82e#2')
        mesec_case['_classification_context'] = {
            'enabled': True,
            'resolution': {'status': 'resolved', 'information_need': mesec_case['original_question']},
        }
        b2_extra = {
            'probe_observations': [{
                'probe_id': 'probe_1',
                'question': 'What is established vs undetermined?',
                'answer': 'Context covers subsurface life, not human habitation.',
                'abstained': False,
                'fresh_retrieval': False,
                'verification': {'claims': [], 'unresolved': []},
            }],
            'diagnostic_evidence_ledger': {
                'facets': [{'facet_id': 'F1', 'issue_type': 'abstention', 'description': 'Full abstention'}],
                'probe_links': [{'probe_id': 'probe_1', 'facet_ids': ['F1'], 'relation_to_original_answer': 'Partial info available.', 'follow_up_only_behavior': False}],
                'stage_checks': {
                    'Retrieval': {'status': 'supported', 'finding': 'Query drifted to turn 1.'},
                    'Reranking': {'status': 'unresolved', 'finding': 'Unresolved.'},
                    'Generation': {'status': 'supported', 'finding': 'Partial omission.'},
                },
                'follow_up_trace_policy': {'fresh_retrieval_used': False, 'separate_follow_up_traces': []},
            },
        }
        case_b0 = attach_b2_diagnostics(mesec_case, b2_extra, condition='b0')
        case_b2 = attach_b2_diagnostics(mesec_case, b2_extra, condition='b2')

        b0_ret = conversation_scope.append_multiturn_context('Assess ONLY retrieval.\n', case_b0)
        b2_ret = conversation_scope.append_multiturn_context('Assess ONLY retrieval.\n', case_b2)
        self.assertNotIn('B2 ADAPTIVE FOLLOW-UP DIAGNOSTICS', b0_ret)
        self.assertIn('B2 ADAPTIVE FOLLOW-UP DIAGNOSTICS', b2_ret)
        self.assertIn('Query drifted to turn 1.', b2_ret)
        self.assertNotIn('Partial omission.', b2_ret)

        b2_gen = conversation_scope.append_multiturn_context('Assess generation.\n', case_b2)
        self.assertIn('Partial omission.', b2_gen)
        self.assertIn('probe_1', b2_gen)

        self.assertEqual(predicted_labels({'all_supported_failures': ['E4', 'E12'], 'supported_failures': ['E12']}), {'E4', 'E12'})

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            case_dir = root / 'cases' / 'case_001'
            case_dir.mkdir(parents=True)
            sel = [{'query_id': 'Vector:2f484ad8f3baf91136f040855892c82e#2', 'conversation_id': '2f484ad8f3baf91136f040855892c82e',
                    'original_turn': 2, 'source_method': 'Vector', 'conversation_number': 'C20'}]
            (root / 'selection.json').write_text(json.dumps({'selection': sel}), encoding='utf-8')
            (root / 'inputs.json').write_text(json.dumps([{
                'query_id': sel[0]['query_id'], 'question': mesec_case['original_question'],
                'original_rag_answer': mesec_case['original_rag_answer'], 'conversation_history': [],
                'generation_context': mesec_case['generation_context'],
            }]), encoding='utf-8')
            (case_dir / 'classification_input.json').write_text(json.dumps({
                'case_id': sel[0]['query_id'], 'probe_observations': b2_extra['probe_observations'],
            }), encoding='utf-8')
            (case_dir / 'classification_result_b0.json').write_text(json.dumps({
                'engine': 'mesec', 'condition': 'b0', 'model': 'stub',
                'prediction': {'all_supported_failures': [], 'pipeline_diagnostics': {'findings': {}}},
            }), encoding='utf-8')
            (case_dir / 'classification_result.json').write_text(json.dumps({
                'engine': 'mesec', 'condition': 'b2', 'model': 'stub',
                'prediction': {'all_supported_failures': ['E12'], 'pipeline_diagnostics': {'findings': {}}},
            }), encoding='utf-8')
            report = evaluate(root, Path('Annotate_result'))
            self.assertEqual(report['summary']['tp'], 1)
            self.assertEqual(report['b0_comparison']['b2_summary']['micro_f1'], 1.0)
            self.assertEqual(report['b0_comparison']['b0_summary']['micro_f1'], 0.0)
            self.assertEqual(report['b0_comparison']['per_case_diff'][0]['b2_gained_tp'], ['E12'])
            page = case_page(root, 1)
            self.assertIn('MESEC B0', page)
            self.assertIn('E12', page)


if __name__ == '__main__':
    unittest.main()
