"""Fresh-session diagnostic execution, with injectable existing RAG components."""
from copy import deepcopy
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from hashlib import sha256
import time

from module_a import analyzer as a
from module_b.contracts import checked
from module_b.dynamic import observation_projection


@dataclass(frozen=True)
class ProbeConfig:
    architecture: str
    index_release: str
    pipeline_sha256: str
    retrieval_k: int = 20
    selected_k: int = 5
    generation: dict = field(default_factory=dict)

    def validate(self):
        a.require(self.architecture in {'Vector', 'Dragonball', 'HippoRag', 'Raptor', 'SelfRAG'}, 'unknown_architecture')
        a.require(isinstance(self.index_release, str) and bool(self.index_release), 'missing_index_release')
        a.require(isinstance(self.pipeline_sha256, str) and len(self.pipeline_sha256) == 64 and
                  all(c in '0123456789abcdef' for c in self.pipeline_sha256), 'missing_pipeline_pin')
        a.require(type(self.retrieval_k) is int and type(self.selected_k) is int and
                  0 < self.selected_k <= self.retrieval_k, 'invalid_retrieval_configuration')
        a.require(set(self.generation) <= {'model','temperature','max_output_tokens','top_p','seed'}, 'unapproved_generation_field')


@dataclass
class ProbeEvidence:
    answer: str | None
    retrieved: list | None
    selected: list | None
    query: str | None = None
    status: str = 'completed'
    retrieval_complete: bool = False
    context_verified: bool = False
    actual_history: list = field(default_factory=list)
    usage: dict = field(default_factory=dict)
    failure_category: str | None = None


class RetrievalGenerationBackend:
    """Reuse retrieve(query, k), a supplied selector, and generate(messages).

    No index build, historical run, rewrite, resume cache or fallback is invoked.
    render(question, selected) returns the exact generator messages. Effective
    context is verified only when the separately pinned capture callback supplies
    the actual effective passage texts; otherwise selection stays audit-only.
    """
    def __init__(self, architecture, retriever, selector, generator, render, capture_context=None, *, configuration_sha256=None):
        self.architecture = architecture
        self.retriever, self.selector, self.generator, self.render = retriever, selector, generator, render
        self.capture_context = capture_context
        self.configuration_sha256 = configuration_sha256

    def execute(self, request):
        config = request['configuration']
        a.require(config['architecture'] == self.architecture, 'architecture_mismatch')
        a.require(self.configuration_sha256==a.digest(config),'backend_configuration_mismatch')
        q = request['question']
        retrieved = self.retriever.retrieve(q, config['retrieval_k'])
        def record(item):
            row = item.to_record() if hasattr(item, 'to_record') else item
            # Source metadata/title/score are not arbitrary model-facing context.
            return {'id': str(row.get('id', row.get('chunk_id', ''))), 'text': row['text'],
                    **{k:row[k] for k in ('chunk_id','doc_id') if row.get(k) is not None}}
        try:
            selected = self.selector(q, retrieved, config['selected_k'])
            messages = self.render(q, selected)
        except Exception:
            return ProbeEvidence(None,[record(x) for x in retrieved],None,query=q,status='failed',
                                 retrieval_complete=True,failure_category='selection')
        try:
            answer = self.generator.generate(messages)
        except Exception:
            return ProbeEvidence(None,[record(x) for x in retrieved],[record(x) for x in selected],query=q,
                                 status='failed',retrieval_complete=True,failure_category='generation')
        usage=getattr(self.generator,'last_usage',None)
        if not isinstance(usage,dict):
            usage=getattr(self.generator,'last_metadata',{}).get('usage') or {}
        usage={ {'prompt_tokens':'input_tokens','completion_tokens':'output_tokens'}.get(k,k):v for k,v in usage.items() }
        try:
            effective = None if self.capture_context is None else self.capture_context(messages, selected, self.generator)
        except Exception:
            return ProbeEvidence(answer,[record(x) for x in retrieved],[record(x) for x in selected],query=q,
                                 status='incomplete',retrieval_complete=True,failure_category='capture',usage=deepcopy(usage))
        return ProbeEvidence(answer, [record(x) for x in retrieved],
            [record(x) for x in selected] if effective is None else effective,
            query=q, retrieval_complete=True, context_verified=effective is not None,
            usage=deepcopy(usage))


class ProbeExecutor:
    def __init__(self, config, backend):
        config.validate()
        if isinstance(backend,RetrievalGenerationBackend):
            a.require(backend.configuration_sha256==a.digest(asdict(config)),'backend_configuration_mismatch')
        self.config, self.backend = config, backend

    def execute(self, run, selected):
        a.require(selected['context_policy'] == 'fresh', 'diagnostic_context_policy_changed')
        a.require(getattr(self.backend, 'architecture', None) == self.config.architecture, 'architecture_mismatch')
        request = dict(question=selected['draft']['question'], original_case_id=run.owner.parent_case_id,
            diagnostic_turn_id=a.digest([asdict(run.owner),run.step,selected['candidate_id']])[:32],
            sequence=run.step, architecture=self.config.architecture, conversation_history=[],
            context_policy='fresh', configuration=asdict(self.config))
        started = datetime.now(timezone.utc).isoformat()
        clock = time.monotonic()
        error = None
        try:
            evidence = self.backend.execute(deepcopy(request))
            a.require(isinstance(evidence, ProbeEvidence), 'invalid_probe_evidence')
            a.require(evidence.actual_history == [], 'diagnostic_history_policy_violation')
            a.require(evidence.status in {'completed','incomplete','failed'}, 'invalid_probe_status')
            a.require(evidence.failure_category in {None,'selection','generation','capture'},'invalid_failure_category')
            a.require(type(evidence.retrieval_complete) is bool and type(evidence.context_verified) is bool,
                      'invalid_trace_completeness')
            a.require(evidence.answer is None or isinstance(evidence.answer,str),'invalid_probe_answer')
            a.require(evidence.query is None or isinstance(evidence.query,str) and bool(evidence.query.strip()),'invalid_probe_query')
            a.require(isinstance(evidence.usage,dict),'invalid_probe_usage')
        except Exception as exc:
            error = type(exc).__name__  # Never echo backend exception text or credentials.
            evidence = ProbeEvidence(None, None, None, status='failed')
        status = evidence.status
        if status == 'completed' and (not isinstance(evidence.answer,str) or not evidence.answer.strip()):
            status = 'incomplete'
        if status == 'failed' or isinstance(evidence.answer,str) and not evidence.answer.strip():
            evidence.answer = None
        identities={}
        def passages(rows, stage):
            if rows is None:
                identities[stage]=None
                return None
            a.require(isinstance(rows,list), 'invalid_probe_passages')
            result = [];bindings=[]
            for pos,row in enumerate(rows,1):
                a.require(isinstance(row,dict) and set(row) <= {'id','chunk_id','doc_id','text'} and
                          isinstance(row.get('text'),str), 'unapproved_probe_passage_field')
                a.require(all(type(row[k]) in (str,int) for k in ('id','chunk_id','doc_id') if k in row),
                          'invalid_probe_passage_identity')
                key = str(row.get('id',row.get('chunk_id',pos)))
                pid = a.digest([request['diagnostic_turn_id'],'passage',key])[:32]
                result.append(dict(passage_id=pid, rank=pos, text=row['text']) if stage=='R0' else
                              dict(passage_ids=[pid], ordinal=pos, effective_text=row['text']))
                bindings.append(dict(passage_id=pid,occurrence=pos,
                    backend_chunk_id=str(row.get('chunk_id',row.get('id'))) if row.get('chunk_id',row.get('id')) is not None else None,
                    doc_id=str(row['doc_id']) if row.get('doc_id') is not None else None))
            identities[stage]=bindings
            return result
        try:
            retrieved = passages(evidence.retrieved,'R0')
            selected_passages = passages(evidence.selected,'C0')
            a.require(not evidence.context_verified or selected_passages is not None,'missing_captured_context')
            c0 = selected_passages if evidence.context_verified else None
        except Exception as exc:
            error=type(exc).__name__
            evidence=ProbeEvidence(None,None,None,status='failed',failure_category='capture')
            status='failed';retrieved=selected_passages=c0=None
            identities={'R0':None,'C0':None}
        event = dict(owner=asdict(run.owner), sequence=run.step, question_id=selected['candidate_id'],
            question=request['question'], probe_type=selected['draft']['probe_type'], context_policy='fresh',
            execution_status=status, status={'completed':'observed','incomplete':'partial','failed':'failed'}[status],
            response=evidence.answer, q_ret=evidence.query, q_ret_status='recorded' if evidence.query is not None else 'unavailable',
            r0_status=('recorded' if evidence.retrieval_complete else 'partial') if retrieved is not None else 'unavailable',
            R0=retrieved, c0_status='verified' if c0 is not None else 'unavailable', C0=c0,
            reported_values=[], reported_claims=[] if evidence.answer is None else
                [dict(text=evidence.answer,source_ref='response')])
        raw = a.serialize(event)
        checked('observation',raw)
        observation_projection(event,'obs-'+str(run.step))
        receipt = dict(request=request, request_sha256=a.digest(request), started_at=started,
            finished_at=datetime.now(timezone.utc).isoformat(), runtime_seconds=time.monotonic()-clock,
            execution_status=status, observation_sha256=sha256(raw).hexdigest(),
            actual_diagnostic_history=[], original_execution_replaced=False,
            selected_documents_unverified=None if evidence.context_verified else selected_passages,
            error_type=error, failure_category=evidence.failure_category,usage={k:v for k,v in evidence.usage.items()
                if k in {'input_tokens','output_tokens','total_tokens','requests','retry_requests','repair_requests'}
                and type(v) is int and v >= 0}, source='new_diagnostic_execution')
        receipt['passage_identities']=identities
        receipt['passage_identities_sha256']=a.digest(identities)
        receipt['usage_status']='reported' if receipt['usage'] else 'unavailable'
        return event, receipt
