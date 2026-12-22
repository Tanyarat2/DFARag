"""Terminal adapter to the maintained classifier's supported diagnostic interface."""
from copy import deepcopy
import json

from module_a import analyzer as a


RECONSTRUCTED_CONTEXT = 'saved_reranked_top5_reconstructed'


class UnsupportedDiagnosticEngine(ValueError):
    pass


class FinalMapper:
    def __init__(self, runner, *, engine='legacy-b2', max_passes=2):
        if engine != 'legacy-b2':
            raise UnsupportedDiagnosticEngine('Staged A/C rejects method b2 and does not expose the supported probe-aware workflow. Use legacy-b2 or separately authorize a staged integration design; no silent fallback.')
        self.runner, self.max_passes, self.engine = runner, max_passes, engine

    @staticmethod
    def prepare(run, original_case, receipts, stopping):
        from error_classification.evidence_staged_method.data.case_io import without_failure_labels
        case = without_failure_labels(deepcopy(original_case))
        from .condition_evidence import FrozenBase,b2_package
        base = FrozenBase.from_case(case)
        trace = a.parse(run.original.trace)
        a.require(case['original_question']==trace['q0'] and case['original_rag_answer']==trace['a0'], 'mapper_original_identity_mismatch')
        reconstructed = (trace['C0'] is None and trace.get('c0_status') == 'unavailable' and
            (case.get('pipeline_metadata') or {}).get('generation_context_basis') == RECONSTRUCTED_CONTEXT)
        for original, projected, key in [('retrieved_candidates','R0','text'),('generation_context','C0','effective_text')]:
            values = case.get(original)
            if original == 'generation_context' and reconstructed:
                # Module A saw no generator input (unavailable); the classifier keeps an explicitly labelled
                # reconstruction (saved reranked top 5). Every other mismatch is still rejected.
                continue
            a.require((values is None)==(trace[projected] is None), 'mapper_original_trace_mismatch')
            if values is not None:
                a.require([x['text'] for x in values]==[x[key] for x in trace[projected]], 'mapper_original_trace_mismatch')
        history = case.get('conversation_history',[])
        a.require([(h['role'],h.get('content',h.get('text'))) for h in history] ==
                  [(h['role'],h['text']) for h in trace['H'] or []], 'mapper_original_history_mismatch')
        a.require(not case.get('probe_observations') and not case.get('subquestions'), 'mapper_cross_run_evidence')
        events = run.state['observations']
        a.require(len(events)==len(receipts),'mapper_receipt_count_mismatch')
        committed = [row for row in run.audit if 'observation_sha256' in row]
        commitments = [row['observation_sha256'] for row in committed]
        a.require([r['observation_sha256'] for r in receipts]==commitments,'mapper_observation_commitment_mismatch')
        probes, questions = [], []
        for index,(event,receipt) in enumerate(zip(events,receipts),1):
            a.require(receipt['request']['original_case_id']==run.owner.parent_case_id and
                      receipt['request']['sequence']==index and receipt['request']['question']==event['question'], 'mapper_receipt_identity_mismatch')
            a.require(receipt['request_sha256']==a.digest(receipt['request']) and
                      receipt['actual_diagnostic_history']==[],'mapper_request_commitment_mismatch')
            identities=receipt.get('passage_identities')
            if identities is not None:
                a.require(a.digest(identities)==receipt.get('passage_identities_sha256'),'mapper_passage_identity_mismatch')
            def rows(items, selected=False):
                if items is None:
                    return None
                result=[dict(chunk_id=(p['passage_ids'][0] if selected else p['passage_id']),
                             text=p['effective_text'] if selected else p['text'],
                             **({'ordinal':p['ordinal']} if selected else {'retrieval_rank':p['rank']})) for p in items]
                if identities is not None:
                    bindings=identities['C0' if selected else 'R0']
                    a.require(isinstance(bindings,list) and len(bindings)==len(result),'mapper_passage_identity_mismatch')
                    for index,(row,binding) in enumerate(zip(result,bindings),1):
                        a.require(binding['passage_id']==row['chunk_id'] and binding['occurrence']==index,
                                  'mapper_passage_identity_mismatch')
                        row.update({k:binding[k] for k in ('backend_chunk_id','doc_id') if binding.get(k) is not None})
                return result
            sid, pid = 'diagnostic_'+str(index), 'probe_'+str(index)
            qid=committed[index-1]['question_id']
            questions.append(dict(id=sid,question=event['question'],type=event['probe_type'],
                                  question_id=qid,diagnostic_turn=index))
            probes.append(dict(probe_id=pid,subquestion_id=sid,question=event['question'],answer=event['response'],
                question_id=qid,diagnostic_turn=index,question_type=event['probe_type'],
                retrieved_candidates=rows(event['R0']), generation_context=rows(event['C0'],True),
                selected_documents_unverified=deepcopy(receipt['selected_documents_unverified']),
                retrieval_query=event['q_ret'], generation_history=[], context_policy='fresh',
                status=event['status'],execution_status=event['execution_status'],
                trace_status=dict(retrieved_candidates=event['r0_status'],generation_context=event['c0_status']),
                provenance=dict(source='new_diagnostic_execution',original_evidence_replaced=False,
                    diagnostic_turn_id=receipt['request']['diagnostic_turn_id'],sequence=index,
                    observation_sha256=receipt['observation_sha256'],configuration=receipt['request']['configuration'],
                    backend_passage_identities=deepcopy(identities),
                    unverified_selection_is_not_effective_generator_context=True),
                answer_epistemic_status='unverified_generated_assertion'))
            probes[-1]['provenance']['execution_mode']=receipt.get('execution_mode','injected_services')
        case['subquestions'], case['probe_observations'] = questions, probes
        case['dynamic_diagnostic_state'] = dict(hypotheses=deepcopy(run.state['hypotheses']),
            interpretation='tentative_F_families_not_E_labels',unknowns=a.parse(run.original.analysis)['unknowns'],
            potentially_addressed=deepcopy(run.state['potentially_addressed']), stopping=deepcopy(stopping),
            unresolved_target_ids=run.diagnostic_state['unresolved_target_ids'],
            investigated_target_ids=run.diagnostic_state['investigated_target_ids'],
            probe_observations_do_not_prove_original_exposure=True)
        base.verify(case)
        b2_package(case)
        return case

    def classify(self, run, original_case, receipts, stopping):
        from error_classification.evidence_staged_method.pipeline.classifier import FailureClassifier
        case = self.prepare(run,original_case,receipts,stopping)
        # Gold/reference evidence is allowed only here. The controller is terminal;
        # neither this case nor its result is passed to planner/reviewer callbacks.
        prediction,audit = FailureClassifier(self.runner,method='b2',max_passes=self.max_passes,max_failures=16).classify(case)
        return dict(prediction=prediction,audit=audit,classifier_input=case,engine=self.engine)
