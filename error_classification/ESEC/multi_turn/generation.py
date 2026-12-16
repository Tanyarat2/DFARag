"""MESEC generation stage.

Part A. E12 Incomplete Answer (Extended): user's definition, 2026-12-07.

Multi-turn only. Nothing frozen is edited; install() swaps module attributes at runtime.

Definition (user): the generator fails to include essential information that is available
in the provided generation context, partially or completely, including unnecessary
abstention when sufficient evidence is available. Criteria:
  1. essential supporting information is available in the generation context;
  2. the response omits some or all of it;
  3. the omission materially affects answer completeness;
  4. if the response abstains, the available evidence must be sufficient for a meaningful answer.

What changes vs the frozen rule:
  - The frozen multi-turn rule needs "a validated correctly answered part" before E12.
    Under the extended definition, a full omission is allowed when the response abstains
    (omission_kind=unnecessary_abstention). The same coverage record must mark that fact
    response_behavior=abstained, acknowledged_limitation=true, with an exact limitation_quote
    from the answer, and abstention_quote must match that limitation_quote.
  - Every other frozen check stays: the fact must be present in actual generator input,
    the aspect must be essential with an exact user-request anchor, support must be in
    selected passages or verified exposed history.
  - Never on a turn the dataset marks UNANSWERABLE (abstaining there is correct; see E9).

Part B. Claim subjects: an unverifiable relationship SUBJECT no longer sinks a whole claim judgment.

Problem found in Raptor r2 (2026-12-08 audit): 10/20 turns ended with
'Assess every mapped claim_id exactly once'. That message is misleading: luna did judge
every claim, but ~146 of ~190 batch validation errors were one rule:
'Source relationship subject must name actual text in its selected generator context'.
The rule was built for Dragon Ball (company/person names). On fiqa, luna writes generic
subjects ('you', 'the buyer', 'Greece'); when one subject is not verbatim in the passage,
the whole judgment fails, the batch is retried, and claims end up unresolved (no E10/E13/
E14 assessment for them at all).

Fix (multi-turn only, frozen files untouched): before the frozen validator runs, a source
relationship subject that does not occur in its selected generator passages is set to null
(the frozen prompt already says 'otherwise use null'). The original text is kept in
comparison['mt_v1_unverified_subjects'] for audit. Nothing is loosened for claims that NEED
a subject: an entity misapplication (E13 'changed' with the 'entity' dimension) still
requires verified subjects and still fails under the frozen rule.
"""
import contextvars
import copy
import re
import dataclasses
import sys

from error_classification.evidence_staged_method.taxonomy import labels
from error_classification.evidence_staged_method.evidence import multiturn_reliability as reliability
from error_classification.evidence_staged_method.evidence import multiturn_generation
from error_classification.evidence_staged_method.evidence import generation_claims
from error_classification.evidence_staged_method.evidence import answer_provenance as ap
from error_classification.evidence_staged_method.evidence.fact_map import catalog
from error_classification.evidence_staged_method.evidence.history_evidence import enabled
from error_classification.ESEC.multi_turn.prompts import (E12_EXTENDED, STEP6_7_E12_RULE_ENGINE_TEXT, STEP6_7_E12_RULE_MESEC_TEXT,
                                              STEP7_E12_OMISSION_ENGINE_TEXT, STEP7_E12_OMISSION_MESEC_TEXT)

E12_POLICY = 'mt_v1_e12_extended_v2'
CORRECT_PART_ERROR = 'E12 requires a validated correctly answered part of the requested need'
MIN_QUOTE = 8

_FROZEN_E12 = {}
# Response behavior per fact_id from the same coverage record, set while findings_from_claims runs.
_BEHAVIORS = contextvars.ContextVar('mt_v1_e12_behaviors', default=None)


def _unanswerable(case):
    recorded = (case.get('pipeline_metadata') or {}).get('recorded_answerability')
    if isinstance(recorded, dict):
        recorded = recorded.get('answerability') or recorded.get('label')
    return isinstance(recorded, str) and recorded.strip().upper() == 'UNANSWERABLE'


def add_omission_contract(omission):
    _FROZEN_E12['add_omission_contract'](omission)
    omission['properties'].update(
        omission_kind={'type': 'string', 'enum': ['partial_omission', 'unnecessary_abstention']},
        abstention_quote={'type': ['string', 'null']})
    omission['required'] = list(omission['properties'])


def omission_errors(item, case, assessments):
    errors = _FROZEN_E12['omission_errors'](item, case, assessments)
    if item.get('omission_kind') != 'unnecessary_abstention':
        return errors
    quote = item.get('abstention_quote')
    answer = case.get('original_rag_answer') or ''
    errors = [e for e in errors if e != CORRECT_PART_ERROR]
    if not isinstance(quote, str) or len(quote.strip()) < MIN_QUOTE or quote not in answer:
        errors.append('Unnecessary-abstention E12 needs an exact abstention quote from the answer')
    if _unanswerable(case):
        errors.append('Abstaining on a dataset-unanswerable request is not E12')
    errors.extend(_abstention_errors(item, quote, answer))
    return errors


def _abstention_errors(item, quote, answer):
    """The same coverage record must show that this fact was actually declined."""
    behaviors = _BEHAVIORS.get()
    behavior = behaviors.get(item.get('fact_id')) if isinstance(behaviors, dict) else None
    if not isinstance(behavior, dict):
        return ['Unnecessary-abstention E12 needs this fact_id response behavior from the same coverage record']
    errors = []
    if behavior.get('response_behavior') != 'abstained' or behavior.get('acknowledged_limitation') is not True:
        errors.append('Unnecessary-abstention E12 needs response_behavior=abstained with acknowledged_limitation=true for this fact')
    limitation = behavior.get('limitation_quote')
    if not isinstance(limitation, str) or len(limitation.strip()) < MIN_QUOTE or limitation not in answer:
        errors.append('Unnecessary-abstention E12 needs an exact limitation_quote from the answer for this fact')
    elif isinstance(quote, str) and quote not in limitation and limitation not in quote:
        errors.append('abstention_quote must match the limitation_quote of the same fact')
    return errors


def findings_from_claims(raw, *args, **kwargs):
    requirements = raw.get('requirements') if isinstance(raw, dict) else None
    behaviors = {r['fact_id']: r for r in requirements if isinstance(r, dict) and isinstance(r.get('fact_id'), str)} \
        if isinstance(requirements, list) else {}
    token = _BEHAVIORS.set(behaviors)
    try:
        return _FROZEN_E12['findings_from_claims'](raw, *args, **kwargs)
    finally:
        _BEHAVIORS.reset(token)


def _categories():
    out = []
    for c in _FROZEN_E12['FAILURE_CATEGORIES']:
        if c.code == 'E12':
            c = dataclasses.replace(c, description=E12_EXTENDED.split(': ', 1)[1])
        out.append(c)
    return tuple(out)


def install_e12():
    if _FROZEN_E12:
        return
    if STEP6_7_E12_RULE_ENGINE_TEXT not in multiturn_generation.INSTRUCTIONS or STEP7_E12_OMISSION_ENGINE_TEXT not in reliability.OMISSION_INSTRUCTIONS:
        raise RuntimeError('Frozen E12 instruction text not found; refusing to patch')
    _FROZEN_E12.update(FAILURE_CATEGORIES=labels.FAILURE_CATEGORIES,
                   add_omission_contract=reliability.add_omission_contract,
                   omission_errors=reliability.omission_errors,
                   findings_from_claims=generation_claims.findings_from_claims)
    new = _categories()
    for module in list(sys.modules.values()):
        if getattr(module, 'FAILURE_CATEGORIES', None) is _FROZEN_E12['FAILURE_CATEGORIES']:
            module.FAILURE_CATEGORIES = new
        if getattr(module, 'findings_from_claims', None) is _FROZEN_E12['findings_from_claims']:
            module.findings_from_claims = findings_from_claims
    multiturn_generation.INSTRUCTIONS = multiturn_generation.INSTRUCTIONS.replace(STEP6_7_E12_RULE_ENGINE_TEXT, STEP6_7_E12_RULE_MESEC_TEXT)
    reliability.OMISSION_INSTRUCTIONS = reliability.OMISSION_INSTRUCTIONS.replace(STEP7_E12_OMISSION_ENGINE_TEXT, STEP7_E12_OMISSION_MESEC_TEXT)
    reliability.add_omission_contract = add_omission_contract
    multiturn_generation.add_omission_contract = add_omission_contract
    reliability.omission_errors = omission_errors


# ---------------- Part B: unverifiable claim subjects ----------------

SUBJECT_POLICY = 'mt_v1_unverified_subject_to_null_v1'
_FROZEN_SUBJECT = {}


def _occurs(subject, text):
    return re.search(r'(?<!\w)' + re.escape(subject) + r'(?!\w)', text, re.I) is not None


def null_unverified_subjects(judgment, passages, case):
    """Return (judgment copy, nulled list). Same occurrence test as the frozen strict path."""
    judgment = copy.deepcopy(judgment)
    comparison = judgment.get('comparison') if isinstance(judgment, dict) else None
    edges = comparison.get('source_relations') if isinstance(comparison, dict) else None
    nulled = []
    if not isinstance(edges, list):
        return judgment, nulled
    records = catalog(case or {}, 'GH')
    for edge in edges:
        if not isinstance(edge, dict):
            continue
        subject, selections = edge.get('subject'), edge.get('passages')
        if not isinstance(subject, str) or not subject.strip() or not isinstance(selections, list):
            continue
        if any(not isinstance(i, str) or i not in passages for i in selections):
            continue   # the frozen validator reports bad passage IDs itself
        contexts = [records[passages[i]['ref']]['quote'] for i in selections if passages[i].get('ref') in records]
        if contexts and not any(_occurs(subject, text) for text in contexts):
            nulled.append({'subject': subject, 'passages': list(selections)})
            edge['subject'] = None
    return judgment, nulled


def validate_meaning_comparison(judgment, passages, **kwargs):
    case = kwargs.get('case')
    if not (isinstance(case, dict) and enabled(case)) or kwargs.get('evidence_roles') is not None:
        return _FROZEN_SUBJECT['validate_meaning_comparison'](judgment, passages, **kwargs)
    fixed, nulled = null_unverified_subjects(judgment, passages, case)
    comparison, evidence, errors = _FROZEN_SUBJECT['validate_meaning_comparison'](fixed, passages, **kwargs)
    if nulled and isinstance(comparison, dict):
        comparison['mt_v1_unverified_subjects'] = nulled
    return comparison, evidence, errors


def install_subjects():
    if _FROZEN_SUBJECT:
        return
    _FROZEN_SUBJECT['validate_meaning_comparison'] = ap.validate_meaning_comparison
    ap.validate_meaning_comparison = validate_meaning_comparison


# ---- Final E13 -> E12 for pure abstentions (adopted 2026-12-09; applied by finalize.py, free) ----
# HippoRAG 80: answers like "I do not have specific information." were read as a claim, compared with the selected
# passages, found 'changed' (the passages do contain it) and labelled E13. Humans gave E13 on none of those 13 turns
# (E12 x10, E4 x4). E13 is a misread inside a substantive answer; a pure abstention makes no claim about the
# evidence, and an unnecessary abstention is E12 (prompts.E12_EXTENDED).
# Turn is an abstention <=> generator_input_assessment.requirements has at least one response_behavior 'abstained'
# and none other than 'abstained' / 'unknown'. Such a turn with E13: remove E13, add E12.
ABSTENTION_POLICY = 'mesec_e13_abstention_to_e12_v1'
_NEUTRAL = {'abstained', 'unknown', None}


def is_abstention(pred):
    behaviors = [r.get('response_behavior') for r in
                 (pred.get('generator_input_assessment') or {}).get('requirements') or []]
    return 'abstained' in behaviors and all(b in _NEUTRAL for b in behaviors)


def apply_e13_abstention(pred):
    """Returns True when the rule changed this turn's final labels."""
    fd = pred.setdefault('final_detection', {})
    labels = set(fd.get('failures') or [])
    hit = is_abstention(pred) and 'E13' in labels
    fd['e13_abstention'] = dict(policy=ABSTENTION_POLICY, abstention=is_abstention(pred), changed=hit)
    if hit:
        fd['failures'] = sorted((labels - {'E13'}) | {'E12'}, key=lambda x: int(x[1:]))
    return hit
