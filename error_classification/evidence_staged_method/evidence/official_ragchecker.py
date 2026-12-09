"""Adapter to the installed, unmodified Amazon RAGChecker/RefChecker packages.

All extraction prompts, entailment prompts/parsers and metric calculations come
from those packages. Our code only adapts inputs, transports model requests,
records provenance and exposes native results to our separate E-code mapper.
"""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import importlib
import importlib.metadata
import inspect
import json
from pathlib import Path
import re
import subprocess

from error_classification.evidence_staged_method.answerability.assessor import gold_answerability


PINNED = {
    'RAGChecker': ('ragchecker','0.1.9','6091f08c00e676e87a970f2aeb4a23a484746348'),
    'RefChecker': ('refchecker','0.2.17','1df1b25cee792ba2b171302e31ca4f768bd67703'),
}
MODULES = ['ragchecker.evaluator','ragchecker.container','ragchecker.metrics','ragchecker.computation',
    'refchecker.base','refchecker.utils','refchecker.extractor.extractor_base',
    'refchecker.extractor.llm_extractor','refchecker.extractor.extractor_prompts',
    'refchecker.checker.checker_base','refchecker.checker.llm_checker','refchecker.checker.checker_prompts']


def official_provenance():
    """Verify the active algorithm files match the preserved official commits."""
    root = Path(__file__).resolve().parents[3]
    result = dict(packages={},module_sha256={},source_modified=False)
    for repository,(package,version,commit) in PINNED.items():
        checkout = root/'third_party'/repository
        if importlib.metadata.version(package) != version:
            raise RuntimeError(f'Install the pinned official {package}=={version} package')
        actual = subprocess.check_output(['git','rev-parse','HEAD'],cwd=checkout,text=True).strip()
        if actual != commit:
            raise RuntimeError('Official source checkout does not match the pinned commit')
        result['packages'][package] = dict(version=version,repository='https://github.com/amazon-science/'+repository,
            commit=commit)
    for name in MODULES:
        module = importlib.import_module(name)
        active = Path(inspect.getfile(module))
        repository = 'RAGChecker' if name.startswith('ragchecker.') else 'RefChecker'
        relative = Path(*name.split('.')).with_suffix('.py')
        source = root/'third_party'/repository/relative
        # Compare against Git's committed bytes too, rather than trusting a dirty checkout.
        committed = subprocess.check_output(['git','show',PINNED[repository][2]+':'+relative.as_posix()],
            cwd=root/'third_party'/repository)
        if active.read_bytes() != source.read_bytes() or source.read_bytes() != committed:
            raise RuntimeError('Active official algorithm was modified: '+name)
        result['module_sha256'][name] = hashlib.sha256(committed).hexdigest()
    return result


def official_input(case):
    """RAGChecker's retrieved_context is the actual final generator input here."""
    contexts = case.get('generation_context')
    if not isinstance(contexts,list):
        raise ValueError('Official checking requires the saved actual generator context')
    return dict(query_id=str(case['case_id']),query=case['original_question'],
        gt_answer=case.get('gold_answer') or '',response=case['original_rag_answer'],
        retrieved_context=[dict(doc_id=str(c['chunk_id']),text=c['text']) for c in contexts]
            + [dict(doc_id='history:'+str(n),text=h['text'] if isinstance(h,dict) else str(h))
               for n,h in enumerate(case.get('generation_history') or [])])


class OfficialTransport:
    """The official custom_llm_api_func extension; it returns unchanged strings."""
    def __init__(self,runner,workers=3):
        self.runner,self.workers = runner,workers
        self.phase = None
        self.audit = []
        self.warnings = []

    def __call__(self,prompts):
        if not self.phase:
            raise RuntimeError('Name the official phase before dispatching its prompts')
        phase = self.phase
        reasoning = getattr(self.runner,'temperature_policy','send') == 'omit'
        # RefChecker's extension forwards prompts only, not generation arguments.
        # These transport settings are explicit: Mini uses the native 1000/150
        # budgets; Luna gets 7000 to allow its hidden reasoning, and omits temperature.
        tokens = 7000 if reasoning else (1000 if phase.startswith('extract_') else 150)
        temperature = 1e-5 if phase.startswith('extract_') else 0.0
        def one(prompt):
            response = self.runner.ask_text(stage='official_ragchecker_'+phase,prompt=prompt,
                max_completion_tokens=tokens,temperature=temperature)
            text = response['text']
            if not text.strip() or response.get('finish_reason') == 'length':
                raise RuntimeError('Official '+phase+' output was empty or token-truncated; no substitute output was generated')
            return dict(stage='official_ragchecker_'+phase,attempt=1,prompt=prompt,output=text,
                request_hash=response.get('request_hash'),usage=response.get('usage',{}),
                cache_hit=response.get('cache_hit',False),finish_reason=response.get('finish_reason'),
                transport_max_completion_tokens=tokens,
                transport_temperature=None if reasoning else temperature)
        # Exact-prompt caching/coalescing preserves the order expected by the official parser.
        keys = [json.dumps(p,ensure_ascii=False,sort_keys=True) for p in prompts]
        unique = dict(zip(keys,prompts))
        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            replies = list(pool.map(one,unique.values()))
        by_key = dict(zip(unique,replies))
        ordered = [by_key[k] for k in keys]
        self.audit.extend(ordered)
        if not phase.startswith('extract_'):
            for item in ordered:
                prompt = item['prompt']
                if isinstance(prompt,str) and '### Claims:' in prompt:
                    claim_text = prompt.split('### Claims:',1)[1].split('Your answer',1)[0]
                    count = sum(line.lstrip().startswith('(') for line in claim_text.splitlines())
                    returned = len(re.findall(r'\b(?:Entailment|Neutral|Contradiction)\b',item['output'],re.I))
                    if count != returned:
                        self.warnings.append(f'{phase}: official joint parser received {returned} labels for {count} claims; its padding/truncation was left unchanged')
        return [item['output'] for item in ordered]


def native_projection(native):
    """Expose original per-claim/per-context labels, with no invented E-code mapping."""
    contexts = native.get('retrieved_context') or []
    output = {}
    for source,claims_name,matrix_name,against_name in [
        ('response','response_claims','retrieved2response','answer2response'),
        ('gold','gt_answer_claims','retrieved2answer','response2answer')]:
        claims = native.get(claims_name) or []
        matrix = native.get(matrix_name)
        against = native.get(against_name)
        rows = []
        for n,claim in enumerate(claims):
            labels = matrix[n] if isinstance(matrix,list) and n<len(matrix) else None
            if labels is not None and (not isinstance(labels,list) or len(labels)!=len(contexts)
                    or any(label not in ('Entailment','Neutral','Contradiction') for label in labels)):
                raise ValueError('Official per-context result shape is inconsistent')
            rows.append(dict(claim_id=f'{source}_{n+1}',claim=claim,
                context_checks=[dict(chunk_id=c.get('doc_id'),label=label)
                    for c,label in zip(contexts,labels or [])],
                against_gold_or_response=against[n] if isinstance(against,list) and n<len(against) else None))
        output[source+'_claims'] = rows
    return output


def evaluate_official(runner,case):
    """Execute official extraction, four checking relations and official metrics."""
    try:
        from ragchecker import RAGChecker,RAGResults
        from ragchecker.metrics import all_metrics
    except ImportError as exc:
        raise RuntimeError('Official RAGChecker is optional. Use .venvs/ragchecker-official/bin/python; see error_classification/optional/README.md') from exc
    provenance = official_provenance()
    payload = official_input(case)
    results = RAGResults.from_dict(dict(results=[payload]))
    transport = OfficialTransport(runner)
    evaluator = RAGChecker(extractor_name=runner.model,checker_name=runner.model,
        extractor_max_new_tokens=1000,joint_check=True,joint_check_num=5,
        custom_llm_api_func=transport)
    checkpoint = getattr(runner,'official_checkpoint',None)
    def save_checkpoint(phase):
        if checkpoint is not None:
            checkpoint(dict(phase=phase,native_result=json.loads(results.to_json()),
                official_audit=list(transport.audit),provenance=provenance))
    # Explicit phase ordering only supplies transport parameters and audit names.
    # All extraction/checking/metric work below is the official package's code.
    transport.phase = 'extract_response'
    evaluator.extract_claims(results.results,extract_type='response')
    save_checkpoint('extract_response')
    gold_has_answer = gold_answerability(case.get('gold_answer')) == 'answerable'
    if gold_has_answer:
        transport.phase = 'extract_gold'
        evaluator.extract_claims(results.results,extract_type='gt_answer')
        save_checkpoint('extract_gold')
        phases = ['answer2response','response2answer','retrieved2answer','retrieved2response']
    else:
        phases = ['retrieved2response']
    for phase in phases:
        transport.phase = phase
        evaluator.check_claims(results,check_type=phase)
        save_checkpoint(phase)
    # All required intermediate matrices are already present; evaluate uses them.
    transport.phase = 'metrics'
    evaluator.evaluate(results,all_metrics if gold_has_answer else ['faithfulness'])
    save_checkpoint('metrics')
    native = json.loads(results.to_json())
    item = native['results'][0]
    warnings = list(transport.warnings)
    if not item.get('response_claims'):
        warnings.append('Official extractor returned no response claims; zero metrics are not proof of correctness')
    if gold_has_answer and not item.get('gt_answer_claims'):
        warnings.append('Official extractor returned no gold claims; reference coverage is unresolved')
    record = dict(implementation='official_amazon_ragchecker',provenance=provenance,
        settings=dict(model=runner.model,joint_check=True,joint_check_num=5,claim_format='triplet',
            context_scope='actual_generator_input_not_initial_retrieval',
            official_extractor_max_new_tokens=1000,
            transport_max_tokens='Mini: extraction 1000/checking 150; omit-temperature model: 7000 for both',
            gold_metrics_enabled=gold_has_answer),
        input=payload,native_result=native,claim_checks=native_projection(item),
        status='needs_review' if warnings else 'completed',validation_errors=warnings,
        note='Official outputs are preserved. Our separate E-code mapper must establish mechanisms; these metrics do not assign E1–E16.',
        semantic_correctness_verified=False)
    return record,transport.audit
