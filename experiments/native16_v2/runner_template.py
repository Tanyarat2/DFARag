"""Four whole-turn workers: fresh native questions, then new B2 classification.

B0 and human annotations are immutable snapshots. GPU stages share the existing
exclusive GPU queue; no independent resident model copies are started together.
"""
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from types import SimpleNamespace
import copy
import fcntl
import hashlib
import json
import os
import shutil
import signal
import sys
import threading
import time

EXP=Path(__file__).resolve().parent
RUNTIME=EXP/'.runtime'
RUN=EXP/'run'
ROOT=EXP.parents[2]
OLD=Path(json.loads((EXP/'experiment_manifest.json').read_text())['baseline_run'])
sys.path.insert(0,str(RUNTIME))
from Question_generation.B2 import live_pilot as pilot
from Question_generation.B2.annotation_gold import gold_vote_summary
from failure_classification.errorclassification.api.client import ClassifierRunner
from failure_classification.errorclassification.pipeline.classifier import FailureClassifier

def read(path):return json.loads(Path(path).read_text())
def digest(value):return hashlib.sha256(json.dumps(value,sort_keys=True).encode()).hexdigest()
def filehash(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n')
    temporary.replace(path)
def labels(prediction):
    return set(prediction.get('all_supported_failures',
        (prediction.get('supported_failures') or [])+(prediction.get('automatically_assigned_failures') or [])))

STOP=threading.Event()
MUTEX=threading.RLock()
STATES={}
MANIFEST=read(EXP/'experiment_manifest.json')
CASES=read(RUN/'inputs.json')
SELECTION=read(EXP/'selection.json')['selection']
START=time.time()
SETTINGS={'max_passes':2,'max_failures':16,'runtime_sha256':digest(MANIFEST['runtime_sha256']),
    'corpus_sha256':filehash(EXP/'corpus_manifest.json'),'experiment_id':EXP.name, 'version':'native16-v2',
    'driver_sha256':MANIFEST['driver_sha256']}

class CheckedRunner(ClassifierRunner):
    def ask_json(self,**kwargs):
        response=super().ask_json(**kwargs)
        if response.get('error') and 'invalid_output' not in response:
            error=RuntimeError(response['error'])
            error.status_code=response.get('http_status')
            raise error
        return response

def update(i,**fields):
    with MUTEX:
        key=f'case_{i:03d}'
        STATES[key]={**STATES.get(key,{}),**fields,'updated_at_unix':time.time()}
        completed=sum(s.get('state')=='complete' for s in STATES.values())
        progress={'experiment_id':EXP.name,'workers':4,'max_concurrent_turns':4,
            'gpu_stage_concurrency':1,'total_turns':16,'completed_turns':completed,
            'running_turns':sum(s.get('state')=='running' for s in STATES.values()),
            'error_turns':sum(s.get('state')=='error' for s in STATES.values()),
            'b0_reused':16,'b0_new_model_requests':0,'gold_policy':'frozen_original',
            'elapsed_seconds':round(time.time()-START),'jobs':dict(STATES)}
        write(RUN/'experiment_progress.json',progress)
        write(RUN/'classification_progress.json',{
            'condition':'b2','workers':4,'total_jobs':16,'completed_jobs':completed,
            'running_jobs':sum(s.get('state')=='running' and s.get('phase')=='b2_classification' for s in STATES.values()),
            'error_jobs':progress['error_turns'],'baseline_b0_reused':16,'jobs':dict(STATES)})

def passage(p):
    result={'chunk_id':str(p.get('chunk_id') or p.get('id')),'text':p['text']}
    for key in ['doc_id','title','retrieval_rank','retrieval_score','rerank_rank','rerank_score','source_passage_ids']:
        if key in p:result[key]=p[key]
    return result

def build_input(i,meta):
    folder=RUN/'cases'/f'case_{i:03d}'
    record,=read(folder/'diagnostic_results.json')
    assert record['query_id']==meta['query_id'] and pilot.case_done(folder), 'B2 requires at least one accepted answered probe'
    base=read(EXP/'classifier_bases'/f'case_{i:03d}.json')
    assert base['original_question']==meta['question'] and base['original_rag_answer']==meta['original_rag_answer']
    base['subquestions']=[t['question'] for t in record['turns']]
    base['probe_observations']=[]
    for number,t in enumerate(record['turns'],1):
        trace=t['rag_trace']
        base['probe_observations'].append({'probe_id':f'probe_{number}','question':t['question'],'answer':t['response'],
            'retrieved_candidates':[passage(p) for p in trace.get('retrieved_candidates') or []],
            'generation_context':trace['generation_context'],'fresh_retrieval':trace['fresh_retrieval'],
            'backend':trace['backend'],'question_review':t.get('question_review'),
            'verification_status':'not_assessed','scope':'Fresh follow-up execution; not proof of original retrieval/generation.'})
    base['classification_policy']+= (
        ' Corpus document identity was verified on the original records. E4 may cite exact reference_passages '
        'as evaluator reference-document evidence when reference_passages_verified=true; these references '
        'were not necessarily supplied to the original generator. Use the unchanged document thresholds. '
        'Use conservative summary-membership bounds: uncertain facts do not force every threshold to unknown. Select reference_* catalog records rather than typing document IDs as passage IDs. Do not assign probe-only failures to the original turn.')
    write(folder/'classification_input.json',base)
    return base

def classify(i,meta):
    folder=RUN/'cases'/f'case_{i:03d}'
    case=build_input(i,meta)
    identity=digest([MANIFEST['experiment_id'],case,MANIFEST['classifier_model'],SETTINGS])
    path=folder/'classification_result.json'
    if path.exists():
        saved=read(path)
        if saved.get('input_sha256')!=identity:raise ValueError('Existing new B2 result has different input/settings')
        return
    for attempt in range(1,4):
        if STOP.is_set():raise RuntimeError('Run stopped')
        update(i,state='running',phase='b2_classification',classifier_attempt=attempt)
        print(f'B2 START case_{i:03d} {meta["source_method"]} {meta["conversation_number"]} T{meta["original_turn"]}; probes={len(case["subquestions"])}',flush=True)
        runner=CheckedRunner(MANIFEST['classifier_model'],{}, {},
            api_base_url='https://openrouter.ai/api/v1',api_key_env='OPENROUTER_API_KEY',
            cache_namespace=MANIFEST['cache_namespace'],cache_path=RUN/'.request_cache'/f'case_{i:03d}'/'b2.json')
        try:
            prediction,audit=FailureClassifier(runner,method='b2',max_passes=2,max_failures=16).classify(case)
            write(path,{'input_sha256':identity,'engine':'failure_classification','condition':'b2',
                'model':MANIFEST['classifier_model'],'case_id':case['case_id'],
                'base_input_sha256':digest(read(folder/'classification_input_b0.json')),
                'classification_input_sha256':digest(case),'experiment_settings':SETTINGS,
                'baseline_policy':'Historical B0 result reused exactly; corpus enrichment applies only to new B2.',
                'prediction':prediction,'audit':audit,'usage':runner.usage,
                'api_calls':runner.api_calls,'cache_hits':runner.cache_hits})
            print(f'B2 DONE case_{i:03d}; labels={sorted(labels(prediction))}; calls={runner.api_calls}',flush=True)
            return
        except Exception as error:
            if getattr(error,'status_code',None) in [400,401,402,403,404] or isinstance(error,(ValueError,TypeError,KeyError,AssertionError)) or attempt==3:
                raise
            print(f'B2 RETRY case_{i:03d}; {type(error).__name__}; paid request cache retained',flush=True)
            if STOP.wait(30):raise RuntimeError('Run stopped')
        finally:runner.client.close()

def whole_turn(i,case,args,env,gpu):
    for attempt in range(1,4):
        if STOP.is_set():return
        update(i,state='running',phase='question_generation_native_rag',turn_attempt=attempt,
            source_method=case['source_method'],conversation=case['conversation_number'],turn=case['original_turn'])
        print(f'TURN START case_{i:03d} {case["source_method"]} {case["conversation_number"]} T{case["original_turn"]}; attempt={attempt}',flush=True)
        try:
            pilot.run_case(i,case,args,pilot.client_options(),env,gpu)
            if not pilot.case_done(pilot.case_path(RUN,i)):
                raise RuntimeError('Question interview remains partial; checkpoints retained')
            classify(i,case)
            update(i,state='complete',phase='complete')
            print(f'TURN DONE case_{i:03d}',flush=True)
            return
        except Exception as error:
            code=getattr(error,'status_code',None)
            classification_failed=STATES.get(f'case_{i:03d}',{}).get('phase')=='b2_classification'
            fatal=(isinstance(error,(pilot.FatalRunError,ValueError,TypeError,KeyError,AssertionError))
                or code in [400,401,402,403,404] or getattr(error,'retryable',None) is False)
            update(i,state='error',phase='stopped' if fatal else 'retry_pending',error_type=type(error).__name__,status_code=code)
            print(f'TURN ERROR case_{i:03d}; {type(error).__name__}; fatal={fatal}; inspect per-stage logs',flush=True)
            if fatal:
                STOP.set()
                raise
            if classification_failed or attempt==3:raise
            if STOP.wait(30):return

def score(rows,key):
    tp=fp=fn=0
    for row in rows:
        gold=set(row['gold']);pred=set(row[key]);tp+=len(gold&pred);fp+=len(pred-gold);fn+=len(gold-pred)
    return {'tp':tp,'fp':fp,'fn':fn,'precision':tp/(tp+fp) if tp+fp else 0,
        'recall':tp/(tp+fn) if tp+fn else 0,'f1':2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0}

def metrics():
    rows=[]
    for i,entry in enumerate(SELECTION,1):
        folder=RUN/'cases'/f'case_{i:03d}';path=folder/'classification_result.json'
        if not path.exists():continue
        gold=gold_vote_summary(EXP/'frozen_gold/Annotate_result',entry)
        baseline=read(folder/'classification_result_b0.json')
        new=read(path)
        rows.append({'case':i,**entry,'gold':sorted(gold['labels']),'reviewers':gold['reviewers'],
            'b0':sorted(labels(baseline['prediction'])),'b2':sorted(labels(new['prediction'])),
            'primary_alignment_verified':i!=15})
    if not rows:
        write(RUN/'gold_metrics.json',{'status':'not_run','available_pairs':0,'total_selected':16,'version':'native16-v2','b0_recomputed':False,'gold_changed':False})
        return
    aligned=[r for r in rows if r['primary_alignment_verified']]
    result={'experiment_id':EXP.name,'status':'complete' if len(rows)==16 else 'partial',
        'total_selected':16,'available_pairs':len(rows),'primary_aligned_available':len(aligned),
        'b0_recomputed':False,'gold_changed':False,'version':'native16-v2','minimum_answered_probes':1,
        'comparison_policy':'New corpus-enriched B2 and fresh6-budget questions versus frozen old B0; combined-method comparison.',
        'unknown_policy':'Gold-positive unresolved labels remain false negatives.',
        'all_available_pairs':{m:score(rows,m) for m in ['b0','b2']},
        'aligned_available_pairs':{m:score(aligned,m) for m in ['b0','b2']},'cases':rows}
    write(RUN/'gold_metrics.json',result)
    md=['# Fresh B2 rerun vs fixed historical B0 and Gold','',
        f'Status: {result["status"]}; {len(rows)}/16 paired results; {len(aligned)}/15 aligned pairs available.',
        'B0 and Gold are reused unchanged. V2 B2 combines minimum-one reviewed/answered probes, history-first targeting, citation resolution, and corpus membership bounds; maximum six probes.',
        'Partial-run scores describe the completed subset only; case15 retains the original answer-variant caveat.','',
        '| Scope | Method | Precision | Recall | F1 | TP | FP | FN |','| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    for name,subset in [('Aligned available pairs',aligned),('All available, provisional',rows)]:
        for m in ['b0','b2']:
            s=score(subset,m);md.append(f'| {name} | {m.upper()} | {s["precision"]:.2%} | {s["recall"]:.2%} | {s["f1"]:.2%} | {s["tp"]} | {s["fp"]} | {s["fn"]} |')
    (RUN/'gold_metrics.md').write_text('\n'.join(md)+'\n')

def validate_frozen():
    if filehash(__file__)!=MANIFEST['driver_sha256']:raise ValueError('Experiment driver changed')
    for rel,expected in MANIFEST['runtime_sha256'].items():
        if filehash(RUNTIME/rel)!=expected:raise ValueError('Runtime code changed: '+rel)
    for rel,expected in MANIFEST['prepared_input_sha256'].items():
        if filehash(EXP/rel)!=expected:raise ValueError('Prepared evidence changed: '+rel)
    for rel,expected in MANIFEST['baseline_sha256'].items():
        if filehash(OLD/rel)!=expected:raise ValueError('Original B0 changed: '+rel)
    for rel,expected in MANIFEST['gold_sha256'].items():
        if filehash(EXP/'frozen_gold'/rel)!=expected:raise ValueError('Frozen Gold changed: '+rel)
    if digest(CASES)!=MANIFEST['original_inputs_sha256']:
        raise ValueError('Original question-generation cases changed')

def main():
    import argparse
    parser=argparse.ArgumentParser();mode=parser.add_mutually_exclusive_group();mode.add_argument('--dry-run',action='store_true');mode.add_argument('--run',action='store_true',help='Explicitly execute paid QG/B2 calls and native GPU stages');args0=parser.parse_args()
    assert len(CASES)==len(SELECTION)==16
    validate_frozen()
    run_args=SimpleNamespace(output_dir=RUN,model=MANIFEST['question_model'],reasoning_effort='low',max_questions=6)
    for i in range(1,17):
        folder=RUN/'cases'/f'case_{i:03d}';folder.mkdir(parents=True,exist_ok=True)
        for name in ['classification_input_b0.json','classification_result_b0.json']:
            source=OLD/'cases'/f'case_{i:03d}'/name;target=folder/name
            if target.exists():assert filehash(target)==filehash(source)
            else:shutil.copyfile(source,target)
    write(RUN/'selection.json',{'selection':SELECTION,'max_probes_per_failed_turn':6,'answer_mode':'live_native_rag','baseline_reused':True})
    write(RUN/'experiment_manifest.json',MANIFEST)
    metrics()
    if not args0.run:
        print('PASS:16 frozen cases,16 exact B0 copies, unchanged Gold, six-question prompt, corpus evidence; no requests.',flush=True)
        return
    if not os.environ.get('OPENROUTER_API_KEY'):raise RuntimeError('OpenRouter credentials not inherited')
    if pilot.client_options()['base_url'].rstrip('/')!='https://openrouter.ai/api/v1':raise ValueError('Unexpected API destination')
    stop_signal=lambda *_:STOP.set()
    signal.signal(signal.SIGTERM,stop_signal);signal.signal(signal.SIGINT,stop_signal)
    env=pilot.worker_environment(RUN)
    env.update(HF_HOME=str(RUN/'.cache/huggingface'),HF_MODULES_CACHE=str(RUN/'.cache/huggingface/modules'),
        HF_DATASETS_CACHE=str(RUN/'.cache/huggingface/datasets'),TORCH_HOME=str(RUN/'.cache/torch'),
        TRITON_CACHE_DIR=str(RUN/'.cache/triton'),CUDA_CACHE_PATH=str(RUN/'.cache/cuda'),
        NUMBA_CACHE_DIR=str(RUN/'.cache/numba'),TORCH_EXTENSIONS_DIR=str(RUN/'.cache/torch_extensions'))
    gpu=pilot.GPUQueue(STOP,retry_delay=30,wait=True)
    errors=[]
    with (RUN/'.run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        groups={}
        for i,case in enumerate(CASES,1):groups.setdefault(case['backend'],[]).append((i,case))
        ordered=[]
        while any(groups.values()):
            for group in groups.values():
                if group:ordered.append(group.pop(0))
        write(EXP/'completion.json',{'status':'running','paid_execution_started':True,'gpu_stage_concurrency':1})
        print(f'RUN START {EXP.name};4 whole-turn workers; exclusive GPU stages; B0 reused16; new B0 requests0.',flush=True)
        with ThreadPoolExecutor(max_workers=4,thread_name_prefix='b2-turn') as pool:
            futures={pool.submit(whole_turn,i,c,run_args,env,gpu):i for i,c in ordered}
            for future in as_completed(futures):
                try:future.result()
                except Exception as error:
                    errors.append({'case':futures[future],'error_type':type(error).__name__})
                    if STOP.is_set():
                        for queued in futures:queued.cancel()
                pilot.collect_results(RUN,CASES)
                metrics()
        validate_frozen()
        metrics()
    completed=sum((RUN/'cases'/f'case_{i:03d}'/'classification_result.json').is_file() for i in range(1,17))
    completion={'status':'complete' if completed==16 and not errors else 'incomplete',
        'paid_execution_started':True,'complete':completed==16 and not errors,'completed_b2':completed,
        'b0_reused':16,'new_b0_model_requests':0,'gold_changed':False,'errors':errors,'stopped':STOP.is_set()}
    write(RUN/'completion.json',completion)
    write(EXP/'completion.json',completion)
    if completed!=16 or errors:raise SystemExit('Incomplete; checkpoints retained. Inspect progress and resume same command.')
    print('ALL DONE:16 fresh interviews and16 new B2 classifications; B0/Gold unchanged.',flush=True)

if __name__=='__main__':main()
