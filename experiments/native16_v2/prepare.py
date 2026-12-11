"""Prepare a new native16 V2 experiment entirely offline; never start inference."""
from pathlib import Path
import argparse
import hashlib
import json
import shutil
import shlex
import sys

from identity import CorpusLookup,original_summaries,required_ids,enrich_case

HERE=Path(__file__).resolve().parent
read=lambda p:json.loads(p.read_text())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
digest=lambda d:hashlib.sha256(json.dumps(d,sort_keys=True).encode()).hexdigest()
def write(p,d):
    p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n')

def execution_interpreter(value):
    # Resolving a venv executable symlink selects the base interpreter and loses
    # its site-packages. Normalize the path while preserving the venv entry.
    interpreter=Path(value or sys.executable).expanduser().absolute()
    if not interpreter.is_file():raise ValueError('Execution Python does not exist')
    return interpreter

def prepare(source,output,corpus,raptor_source,execution_python=None):
    source=Path(source).resolve();output=Path(output).resolve()
    execution_python=execution_interpreter(execution_python)
    if output==source or source in output.parents or output.exists():
        raise ValueError('Use a new, separate output folder; never overwrite or resume V1 into V2')
    done=read(source/'run/completion.json')
    if not done.get('complete') or done.get('completed_b2')!=16:raise ValueError('Parent experiment is not complete')
    cases=read(source/'run/inputs.json');selection=read(source/'selection.json')
    assert len(cases)==len(selection['selection'])==16
    bases=[read(source/'classifier_bases'/f'case_{i:03d}.json') for i in range(1,17)]
    summaries=original_summaries(raptor_source)
    lookup=CorpusLookup(corpus,required_ids(cases,bases,summaries))
    # Validate all inputs before creating the new output directory.
    enriched=[enrich_case(base,meta,lookup,summaries) for base,meta in zip(bases,cases)]
    output.mkdir(parents=True)
    shutil.copytree(HERE/'runtime',output/'.runtime',ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    # The static report joins conversation metadata from Failure_data. This
    # mount is only read by reporting, never added to model inputs.
    report_source = source/'.runtime/Failure_data'
    if not report_source.is_dir():
        report_source = source.parents[2]/'Failure_data'
    if not report_source.is_dir():raise ValueError('Missing report conversation metadata')
    (output/'.runtime/Failure_data').symlink_to(report_source.resolve(), target_is_directory=True)
    shutil.copytree(source/'frozen_gold',output/'frozen_gold')
    shutil.copyfile(HERE/'runner_template.py',output/'run_experiment.py')
    # NV-Embed's custom code loads its tokenizer by model name. Seed that
    # nested offline lookup as well as the explicit model path, using private
    # metadata files and read-only inference links to existing large blobs.
    cached=source/'run/.cache/huggingface/hub/models--nvidia--NV-Embed-v2'
    local=output/'run/.cache/huggingface/hub/models--nvidia--NV-Embed-v2'
    if not cached.is_dir():raise ValueError('Parent offline NV-Embed tokenizer cache is unavailable')
    for p in cached.rglob('*'):
        dest=local/p.relative_to(cached)
        if p.is_dir():dest.mkdir(parents=True,exist_ok=True)
        elif p.is_file():
            dest.parent.mkdir(parents=True,exist_ok=True)
            if p.stat().st_size<30*1024*1024:shutil.copyfile(p,dest)
            else:dest.symlink_to(p.resolve())
    write(output/'run/inputs.json',cases);write(output/'selection.json',selection)
    write(output/'run/selection.json',selection)
    write(output/'corpus_manifest.json',{'policy':'verified_corpus_document_bounds_v2','fingerprints':lookup.fingerprints,
        'original_summary_trace_sha256':sha(Path(raptor_source)),'annotation_labels_used':False})
    baseline={};proofs=[]
    for i,(meta,(base,proof)) in enumerate(zip(cases,enriched),1):
        folder=output/'run/cases'/f'case_{i:03d}'
        folder.mkdir(parents=True,exist_ok=True)
        for name in ('classification_input_b0.json','classification_result_b0.json'):
            relative=f'cases/case_{i:03d}/{name}'
            p=source/'run'/relative;shutil.copyfile(p,folder/name);baseline[relative]=sha(p)
        write(output/'classifier_bases'/f'case_{i:03d}.json',base)
        write(folder/'document_identity_proof.json',proof)
        write(folder/'diagnostic_results.json',[{'query_id':meta['query_id'],'question':meta['question'],
            'rag_answer':meta['original_rag_answer'],'status':'prepared','turns':[],
            'min_questions':1,'max_questions':6,'interview_complete':False}])
        proofs.append({'case':i,'case_id':meta['query_id'],'proof':proof})
        # Prepared placeholders are not valid QG checkpoints; the runner creates
        # fingerprinted interview records when it actually starts.
        (folder/'diagnostic_results.json').unlink()
    write(output/'corpus_identity_proofs.json',proofs)
    runtime_hashes={str(p.relative_to(output/'.runtime')):sha(p)
        for p in sorted((output/'.runtime').rglob('*.py'))}
    gold_hashes={str(p.relative_to(output/'frozen_gold')):sha(p)
        for p in sorted((output/'frozen_gold').rglob('*.json'))}
    input_hashes={str(p.relative_to(output)):sha(p) for p in
        [output/'corpus_manifest.json', output/'corpus_identity_proofs.json',output/'selection.json',
         *sorted((output/'classifier_bases').glob('*.json'))]}
    manifest={'experiment_id':output.name,'version':'native16-v2','parent_experiment':str(source),
        'baseline_run':str(source/'run'),'minimum_answered_questions':1,'max_questions':6,
        'workers':4,'gpu_stage_concurrency':1,'question_model':'openai/gpt-6-luna',
        'classifier_model':'openai/gpt-6-luna','runtime_sha256':runtime_hashes,
        'baseline_sha256':baseline,'gold_sha256':gold_hashes,
        'driver_sha256':sha(output/'run_experiment.py'),'original_inputs_sha256':digest(cases),
        'cache_namespace':'native16_v2_'+hashlib.sha256(str(output).encode()).hexdigest()[:16],
        'fresh_interviews_required':True,'preparation_model_requests':0,
        'execution_requires_explicit_run':True,'execution_python':str(execution_python),
        'prepared_input_sha256':input_hashes,
        'changes':['At least1 reviewed and answered probe; bounded retries; explicit generation_failed.',
            'History-first original intent; repair rejected material targets before stopping.',
            'Canonical reference catalog and unique exact-span doc-ID resolution.',
            'Verified summary-lineage document bounds; separate exact reference-chunk observations.'],
        'unchanged':['Historical B0 predictions','human Gold','original Q/A/history/selected text/order',
            'E4 recall<1; E7 loss>=0.5; E8<2 distinct reference documents in top3 of5.'],
        'comparison_interpretation':'Combined V2 pipeline changes against frozen historical B0; no isolated causal QG claim.'}
    write(output/'experiment_manifest.json',manifest)
    write(output/'run/experiment_manifest.json',manifest)
    write(output/'run/summary.json',{'mode':'live_native_rag','version':'native16-v2','selected_cases':16,
        'completed_cases':0,'completed_probes':0,'status':'prepared_not_run'})
    write(output/'run/gold_metrics.json',{'status':'not_run','available_pairs':0,'total_selected':16,
        'b0_recomputed':False,'gold_changed':False})
    write(output/'completion.json',{'status':'prepared_not_run','new_model_requests':0,'gpu_used':False})
    command=[str(execution_python),'-B','-u',str(output/'run_experiment.py'),'--run']
    (output/'RUN_COMMAND.txt').write_text('Explicit execution command (not started):\n'+ shlex.join(command)+'\n')
    print('Prepared V2:',output)
    print('16 cases; B0/Gold frozen; minimum1/maximum6 probes; new API requests0; GPU use0.')
    return output

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-experiment',type=Path,required=True)
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--corpus-root',type=Path,required=True)
    parser.add_argument('--raptor-source',type=Path,required=True)
    parser.add_argument('--python',dest='execution_python',type=Path,
        help='Python environment for later execution (OpenAI SDK and native RAG dependencies); preparation stays offline')
    args=parser.parse_args()
    prepare(args.source_experiment,args.output_dir,args.corpus_root,args.raptor_source,args.execution_python)
