"""Connect the existing B2 state machine; original classifier evidence is terminal-only."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path

from module_a import analyzer as a
from .dynamic_review import DiagnosticReviewer


def execute_dynamic(run, planner, executor, reviewer: DiagnosticReviewer, mapper, original_case, *, output=None, mode='injected_services'):
    """planner(exact_request_bytes)->bytes; executor/reviewer/mapper are injected.

    No automatic retries/repairs. Durable request/selection precedes a probe;
    failed or missing answers retain their execution receipt and stop dispatch.
    A single combined post-review supplies the existing update and optional stop.
    """
    a.require(not run.state['observations'],'workflow_requires_fresh_run')
    mapper.prepare(run,original_case,[],{'status':'identity_preflight'})
    out = Path(output) if output is not None else None
    if out is not None:
        a.require(not out.exists(), 'output_exists')
        out.mkdir(parents=True)
    def save(name,value):
        if out is not None:
            # Execution metadata may contain finite timing/cost floats. Models
            # receive only the separately validated integer-only projections.
            (out/name).write_text(json.dumps(value,ensure_ascii=False,allow_nan=False,indent=2)+'\n')
    receipts, reviews, events, calls = [], [], [], dict(planning=0,candidate_review=0,probe=0,observation_review=0,final_classification=0)
    stopping = None
    failure = None
    result = None
    while True:
        step = run.step
        try:
            requested = run.request(step)
            if requested['status'] != 'dry_run_ready':
                stopping = requested
                break
            save(f'step{step}_planner_request.json',json.loads(requested['request_bytes']))
            calls['planning'] += 1
            raw = planner(requested['request_bytes'])
            proposed = run.propose(raw,requested['request_sha256'])
            save(f'step{step}_proposed.json',proposed)
            if proposed['status']!='awaiting_independent_review':
                stopping=proposed
                break
            calls['candidate_review'] += 1
            selected = run.select(reviewer.candidates(run,proposed))
            save(f'step{step}_selection.json',selected)
            if selected['status']!='selected_mock':
                stopping=selected
                break
            chosen = selected['candidate']
            # The output file already exists before any controllable RAG dispatch.
            calls['probe'] += 1
            event,receipt = executor.execute(run,chosen)
            receipt['execution_mode']=mode
            save(f'step{step}_probe_event.json',event)
            save(f'step{step}_probe_receipt.json',receipt)
            receipt_hash = sha256(a.serialize(event)).hexdigest()
            if event['execution_status']=='failed' or not event['response']:
                update = dict(observation_sha256=receipt_hash,changes=[],potentially_addressed=[])
                review = None
            else:
                calls['observation_review'] += 1
                update,review = reviewer.observation(run,event,chosen)
                save(f'step{step}_review.json',review)
            save(f'step{step}_state_update.json',update)
            observed = run.observe(a.serialize(event),receipt_sha256=receipt_hash,update_raw=a.serialize(update))
            a.require(observed['status']=='observation_recorded','observation_update_rejected')
            events.append(deepcopy(event)); receipts.append(deepcopy(receipt)); reviews.append(deepcopy(review))
            save('accepted_execution_receipts.json',receipts)
            if event['execution_status']=='failed' or not event['response']:
                stopping = dict(status='incomplete',reason='probe_failed' if event['execution_status']=='failed' else 'missing_diagnostic_answer',used_questions=len(events))
                break
            if review['next_action']=='stop':
                stop = dict(state_sha256=run.stopping_state_sha256,reason=review['stop_reason'],evidence_refs=review['stop_evidence_refs'])
                raw = a.serialize(stop)
                stopping = run.stop(raw,receipt_sha256=sha256(raw).hexdigest())
                save(f'step{step}_stop.json',stopping)
                a.require(stopping['status']=='stopped_early','stop_review_rejected')
                break
        except Exception as error:
            failure = dict(stage='dynamic',step=step,error_type=type(error).__name__,
                           reason=str(error) if isinstance(error,a.Invalid) else None)
            # Invalid/failed artifacts remain on disk. No paid resubmission.
            stopping=dict(status='incomplete',reason='integration_failure',used_questions=len(events))
            break
    save('dynamic_audit.json',run.audit)
    save('review_request_audit.json',reviewer.audit)
    freeze = dict(prediction_execution_started=False,accepted_probe_observations=len(events),
        original_trace_sha256=sha256(run.original.trace).hexdigest(),
        observation_sha256=[sha256(a.serialize(e)).hexdigest() for e in events],stopping=stopping,calls=calls.copy())
    save('diagnostic_freeze.json',freeze)
    if failure is None:
        try:
            calls['final_classification'] += 1
            result = mapper.classify(run,original_case,receipts,stopping)
            save('final_mapper.json',result)
        except Exception as error:
            failure = dict(stage='final_mapping',error_type=type(error).__name__)
    diagnostic_incomplete = (stopping.get('status') in {'incomplete','input_over_limit'} or
                             stopping.get('status','').startswith('invalid_'))
    status = ('incomplete' if failure is not None else 'completed_with_incomplete_diagnostics'
              if diagnostic_incomplete else 'completed')
    summary = dict(status=status,stopping=stopping,original_case_id=original_case['case_id'],
        failure=failure,calls=calls,observations=events,receipts=receipts,diagnostic_reviews=reviews,
        tentative_state=run.diagnostic_state,final_mapping=result,
        semantic_accuracy_measured=False,automatic_retries=0,automatic_repairs=0,execution_mode=mode)
    from .dynamic_completion import CompletionClient
    completion_usage={}
    for name,client in [('planning',getattr(planner,'completion_client',None)),('review',reviewer.complete)]:
        if isinstance(client,CompletionClient):
            completion_usage[name]=dict(requests=client.calls,records=deepcopy(client.records),spending=client.guard.snapshot())
    summary['completion_usage']=completion_usage
    native_runner=getattr(mapper,'runner',None)
    native_usage=getattr(native_runner,'usage',None)
    summary['classifier_token_usage']=({k:v for k,v in native_usage.items()
        if k in {'prompt_tokens','completion_tokens','total_tokens'} and type(v) is int} if isinstance(native_usage,dict) else None)
    guard=getattr(native_runner,'spending_guard',None)
    summary['classifier_spending']=guard.snapshot() if guard is not None else None
    save('status.json',summary)
    return summary
