"""Offline real-artifact regressions and V1 preservation check; no model imports."""
from pathlib import Path
import argparse
import hashlib
import json
import sys

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def read(path):return json.loads(path.read_text())

def validate(experiment,backup_manifest):
    experiment=experiment.resolve();backup=read(backup_manifest);source=Path(backup['source'])
    assert sha(Path(backup['archive']))==backup['archive_sha256'],'Backup archive changed'
    stable={rel:expected for rel,expected in backup['files'].items() if not rel.endswith('.log')}
    for rel,expected in stable.items():assert sha(source/rel)==expected,('V1 changed',rel)
    manifest=read(experiment/'experiment_manifest.json')
    assert sha(experiment/'run_experiment.py')==manifest['driver_sha256']
    for rel,expected in manifest['runtime_sha256'].items():assert sha(experiment/'.runtime'/rel)==expected,rel
    for rel,expected in manifest['prepared_input_sha256'].items():assert sha(experiment/rel)==expected,rel
    for rel,expected in manifest['baseline_sha256'].items():
        assert sha(source/'run'/rel)==sha(experiment/'run'/rel)==expected,rel
    for rel,expected in manifest['gold_sha256'].items():
        assert sha(source/'frozen_gold'/rel)==sha(experiment/'frozen_gold'/rel)==expected,rel
    assert read(source/'run/inputs.json')==read(experiment/'run/inputs.json')
    assert not list((experiment/'run/cases').glob('*/classification_result.json')),'Prepared experiment already has B2 outputs'
    assert not list((experiment/'run/cases').glob('*/diagnostic_results.json')),'Prepared experiment already has new interviews'
    for i in range(1,17):
        old=read(source/'classifier_bases'/f'case_{i:03d}.json')
        new=read(experiment/'classifier_bases'/f'case_{i:03d}.json')
        for key in ('case_id','original_question','original_rag_answer','conversation_history','generation_history','trace_status'):
            assert old.get(key)==new.get(key),(i,key)
        for field in ('retrieved_candidates','generation_context','reference_passages'):
            before=old.get(field);after=new.get(field)
            assert (before is None)==(after is None),(i,field)
            if before is None:continue
            assert len(before)==len(after)
            for a,b in zip(before,after):
                for key,value in a.items():
                    if key not in ('doc_id','document_identity_bounds'):assert b[key]==value,(i,field,key)
    sys.path.insert(0,str(experiment/'.runtime'))
    from failure_classification.errorclassification.evidence.assessment import pipeline_diagnostics
    from failure_classification.errorclassification.validation.validator import EvidenceValidator
    diagnostics={}
    for i in range(1,17):
        c=read(experiment/'classifier_bases'/f'case_{i:03d}.json')
        diagnostics[str(i)]={'case_id':c['case_id'],**pipeline_diagnostics(c)}
    c33=diagnostics['4'];assert c33['failures']==['E4','E7','E8']
    assert c33['reranking']['lost_fraction_bounds']==[.5,1.0]
    assert c33['document_coverage']['missing_document_ids']==['113167','188406','2460']
    c09=diagnostics['13'];assert c09['reranking']['e7_failure'] is False
    chunks=c09['reranking']['reference_chunk_observations']
    assert 'ibmcld_13493-7-1679' not in chunks['retrieved_reference_chunk_ids']
    assert chunks['lost_reference_chunk_ids']==[], 'C09 reference chunk was never retrieved, not lost by reranking'
    assert c09['reranking']['reference_chunk_observations']['assigns_failure_label'] is False
    assert diagnostics['1']['document_coverage']['e4_failure'] is None,'Missing references cannot establish corpus absence'
    c=read(experiment/'classifier_bases/case_016.json')
    citation={'source':'reference_passages','item_id':'ibmcld_03036',
        'quote':'Weak understanding: The number of individual messages with weak understanding. These messages are not classified by an intent, and do not contain any known entities.',
        'observation':'Verified evaluator reference; not original generator evidence.'}
    candidate=c['retrieved_candidates'][0]
    evidence=[citation,{'source':'retrieved_candidates','item_id':candidate['chunk_id'],
        'quote':candidate['text'][:80],'observation':'Original retrieved candidate.'}]
    result=EvidenceValidator(c).validate_label('E4',evidence,[],declared_status='supported')
    assert result['status']=='supported',result
    assert result['citation_resolutions'][0]['item_id']=='ibmcld_03036-2789-4951'
    assert result['evidence'][0]['quote']==citation['quote']
    report={'status':'offline_validation_passed','version':'native16-v2',
        'v1_archive_sha256':backup['archive_sha256'],'v1_non_log_files_preserved':len(stable),
        'b0_files_identical':len(manifest['baseline_sha256']),'gold_files_identical':len(manifest['gold_sha256']),
        'original_cases_identical':16,'original_passage_text_and_order_preserved':True,
        'c33_summary_bounds_regression':'passed','c08_exact_quote_canonical_id_regression':'passed',
        'c09_document_vs_chunk_granularity_regression':'passed',
        'missing_reference_remains_unknown':'passed','new_model_requests':0,'gpu_used':False,
        'interpretation':'Deterministic component checks only; no V2 generated questions, classifier predictions or F1 yet.',
        'diagnostics':diagnostics}
    (experiment/'offline_validation.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k!='diagnostics'},indent=2))
    return report

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment',type=Path,required=True)
    parser.add_argument('--backup-manifest',type=Path,required=True)
    args=parser.parse_args();validate(args.experiment,args.backup_manifest)
