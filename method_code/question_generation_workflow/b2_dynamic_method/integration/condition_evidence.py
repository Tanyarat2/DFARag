"""Evidence partitions for B0, B0+B1 and B0+B2; no inference or new label policy."""
from copy import deepcopy
from dataclasses import dataclass
from hashlib import sha256
import json

from jsonschema import Draft202012Validator
from module_a import analyzer as a
from module_b.contracts import SCHEMAS
from error_classification.evidence_staged_method.data.case_io import without_failure_labels

DIAGNOSTIC_FIELDS=frozenset({'subquestions','xie_coverage','probe_observations',
    'dynamic_diagnostic_state','diagnostic_review_findings'})
CONDITIONS={'B0':'B0','B1':'B0+B1','B2':'B0+B2'}
ALLOWED={'B0':frozenset(),'B1':frozenset({'subquestions','xie_coverage'}),
    'B2':DIAGNOSTIC_FIELDS}
# B2 may carry `xie_coverage` only as PART A of the two-part block (2026-12-07): a static, Xie-style coverage
# judgment of the SAME B2 questions against the original answer and original top 5 (no new RAG call). PART B is
# the new RAG evidence (subquestions, probe_observations, dynamic_diagnostic_state, diagnostic_review_findings).
# The B2-noquery ablation sends PART A alone through the B1 arm, so its JSON is byte-identical to B2's PART A.
STATIC_FIELDS=('subquestions','xie_coverage')
PART_B_FIELDS=frozenset({'probe_observations','dynamic_diagnostic_state','diagnostic_review_findings'})
# Shared limit for every B2 method (team agreement, 2026-12-04: raised from 3 to 6). It is a ceiling, not a target;
# report the questions actually used per case for each method.
MAX_DIAGNOSTIC_QUESTIONS=6
PROBE_TYPES=tuple(SCHEMAS['candidates']['properties']['candidates']['items']['properties']['probe_type']['enum'])


def base_projection(case):
    a.require(isinstance(case,dict),'classifier_case_required')
    return {k:v for k,v in without_failure_labels(case).items() if k not in DIAGNOSTIC_FIELDS}


@dataclass(frozen=True)
class FrozenBase:
    """One immutable sanitized original/reference snapshot for every condition."""
    payload: bytes

    @classmethod
    def from_case(cls,case):
        a.require(isinstance(case,dict),'classifier_case_required')
        a.require(not any(case.get(k) for k in DIAGNOSTIC_FIELDS),'base_contains_diagnostic_evidence')
        return cls(a.serialize(base_projection(case)))

    @property
    def sha256(self):return sha256(self.payload).hexdigest()

    def condition(self,arm,diagnostics=None):
        a.require(arm in CONDITIONS,'unknown_question_generation_method')
        extra=deepcopy(diagnostics if diagnostics is not None else {})
        a.require(isinstance(extra,dict) and set(extra)<=ALLOWED[arm],'condition_evidence_fields')
        # References and original execution fields cannot be overridden here.
        result=json.loads(self.payload)
        result.update(without_failure_labels(extra))
        return result

    def verify(self,case):
        a.require(a.serialize(base_projection(case))==self.payload,'base_evidence_changed_between_conditions')


def condition_receipt(case,arm):
    a.require(arm in CONDITIONS,'unknown_question_generation_method')
    prepared=without_failure_labels(case)
    additions={k:v for k,v in prepared.items() if k in DIAGNOSTIC_FIELDS}
    a.require(not any(v for k,v in additions.items() if k not in ALLOWED[arm]),'condition_evidence_fields')
    from error_classification.evidence_staged_method.taxonomy.labels import TAXONOMY_REVISION
    from error_classification.evidence_staged_method.validation.validator import VALIDATION_POLICY
    from error_classification.evidence_staged_method.answerability.assessor import ANSWERABILITY_POLICY,RESPONSE_PROMPT_POLICY
    return dict(condition=CONDITIONS[arm],base_evidence_sha256=a.digest(base_projection(prepared)),
        diagnostic_evidence_sha256=a.digest(additions),diagnostic_fields=sorted(k for k,v in additions.items() if v),
        target='original_rag_answer',taxonomy_revision=TAXONOMY_REVISION,validation_policy=VALIDATION_POLICY,
        answerability_policy=ANSWERABILITY_POLICY,e9_response_prompt_policy=RESPONSE_PROMPT_POLICY,
        question_types_are_diagnostic_purposes_not_failure_labels=True)


# This schema describes the existing classifier fields as one B2 projection.
# It does not add a duplicate evidence blob to prompts or change model schemas.
B2_SCHEMA={
    '$schema':'https://json-schema.org/draft/2020-12/schema','type':'object','additionalProperties':False,
    'required':['subquestions','probe_observations','dynamic_diagnostic_state'],
    'properties':{
        'subquestions':{'type':'array','maxItems':MAX_DIAGNOSTIC_QUESTIONS,'items':{'type':'object',
            'required':['id','question','type','question_id','diagnostic_turn'],
            'properties':{'id':{'type':'string'},'question':{'type':'string'},'type':{'enum':list(PROBE_TYPES)},
                'question_id':{'type':'string','pattern':'^[0-9a-f]{32}$'},'diagnostic_turn':{'type':'integer','minimum':1,'maximum':MAX_DIAGNOSTIC_QUESTIONS}},
            'additionalProperties':False}},
        'probe_observations':{'type':'array','maxItems':MAX_DIAGNOSTIC_QUESTIONS,'items':{'type':'object',
            'required':['probe_id','subquestion_id','question_id','diagnostic_turn','question','question_type','answer',
                'retrieved_candidates','generation_context','selected_documents_unverified','execution_status','trace_status','provenance',
                'answer_epistemic_status'],
            'properties':{'question_type':{'enum':list(PROBE_TYPES)},'question_id':{'type':'string','pattern':'^[0-9a-f]{32}$'},
                'diagnostic_turn':{'type':'integer','minimum':1,'maximum':MAX_DIAGNOSTIC_QUESTIONS},'answer':{'type':['string','null']},
                'execution_status':{'enum':['completed','incomplete','failed']},
                'retrieved_candidates':{'type':['array','null']},'generation_context':{'type':['array','null']},
                'answer_epistemic_status':{'const':'unverified_generated_assertion'}}}},
        'dynamic_diagnostic_state':{'type':'object','required':['hypotheses','unknowns','stopping','unresolved_target_ids']},
        'diagnostic_review_findings':{'type':'array'},
        'xie_coverage':{'type':'object','required':['sub_questions_with_types']}}}
_probe=B2_SCHEMA['properties']['probe_observations']['items']
_probe['additionalProperties']=False
_probe['properties'].update({k:{'type':'string'} for k in ('probe_id','subquestion_id','question')})
_probe['properties'].update(selected_documents_unverified={'type':['array','null']},
    retrieval_query={'type':['string','null']},generation_history={'const':[]},context_policy={'const':'fresh'},
    status={'enum':['observed','partial','failed']},
    trace_status={'type':'object','required':['retrieved_candidates','generation_context']},
    provenance={'type':'object','required':['source','observation_sha256','diagnostic_turn_id','sequence'],
        'properties':{'source':{'const':'new_diagnostic_execution'},'original_evidence_replaced':{'const':False}}})
for _field,_order in [('retrieved_candidates','retrieval_rank'),('generation_context','ordinal')]:
    _probe['properties'][_field]['items']={'type':'object','additionalProperties':False,
        'required':['chunk_id','text',_order],'properties':{
            'chunk_id':{'type':'string'},'text':{'type':'string'},_order:{'type':'integer','minimum':1},
            'backend_chunk_id':{'type':'string'},'doc_id':{'type':'string'}}}
B2_VALIDATOR=Draft202012Validator(B2_SCHEMA)
B2_VALIDATOR.check_schema(B2_SCHEMA)


def b2_package(case):
    package={k:deepcopy(v) for k,v in case.items() if k in ALLOWED['B2']}
    a.check_schema(B2_VALIDATOR,package,'b2_evidence_package')
    a.require(len(package['subquestions'])==len(package['probe_observations']),'b2_question_log_mismatch')
    for i,(question,probe) in enumerate(zip(package['subquestions'],package['probe_observations']),1):
        a.require(question['id']==probe['subquestion_id'] and question['question']==probe['question'] and
            question['type']==probe['question_type'] and question['question_id']==probe['question_id'] and
            question['diagnostic_turn']==probe['diagnostic_turn']==i,'b2_question_log_mismatch')
    if package.get('xie_coverage'):
        a.require([s.get('sub_question') for s in package['xie_coverage']['sub_questions_with_types']]==
            [q['question'] for q in package['subquestions']],'b2_part_a_question_mismatch')
    return package


def part_a(diagnostics):
    """PART A of a two-part B2 block, in exactly the B1-packet shape that build_b1_packages.packet() writes
    (so the B2-noquery ablation, sent through the B1 arm, gets byte-identical JSON)."""
    cov=diagnostics['xie_coverage']
    return dict(subquestions=[dict(id=f's{i}',question=s['sub_question'],type=s['type'])
        for i,s in enumerate(cov['sub_questions_with_types'],1)],xie_coverage=deepcopy(cov))


def two_part(diagnostics):
    """(PART A, PART B) when a block has both static coverage and new RAG evidence, else None."""
    if not diagnostics.get('xie_coverage') or not any(diagnostics.get(k) for k in PART_B_FIELDS):return None
    return part_a(diagnostics),{k:deepcopy(v) for k,v in diagnostics.items() if k!='xie_coverage'}
