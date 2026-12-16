"""MESEC prompt map: every LLM prompt, named by what it does, and where each part of its text is written.

Read this first to find a prompt. It only points at the real texts (imports, never copies), so it cannot
drift from what is sent. The engine (evidence_staged_method) is checksum-locked, so its generic names
(several modules call their text INSTRUCTIONS) are not renamed there; this map gives them purpose names.

`python -m error_classification.ESEC.multi_turn.prompt_map` prints the map.
tests/test_prompt_map.py checks it against real prompts sent in a saved run (classification_prompts/full_example).
"""
import importlib

ENGINE = 'error_classification.evidence_staged_method'
MESEC = 'error_classification.ESEC.multi_turn'

# Shared rule blocks appended to several step prompts. name -> (module, attribute, purpose)
SHARED_PARTS = {
    'HISTORY_EXPOSURE_RULES': (f'{ENGINE}.evidence.history_evidence', 'INSTRUCTIONS',
                               'Which earlier turns the generator really saw; history is not proof of truth'),
    'REWRITE_HINT_RULES': (f'{ENGINE}.evidence.question_hint', 'INSTRUCTIONS',
                           'How to treat the RAG query rewrite. MESEC hides the rewrite (always null), so these rules have no data'),
    'DOCUMENT_TEXT_GUIDE': (f'{ENGINE}.evidence.document_text_pool', 'GUIDE',
                            'How to point at exact document text by reference instead of copying it'),
    'CLAIM_TYPE_RULES': (f'{ENGINE}.evidence.claim_types', 'INSTRUCTIONS',
                         'Kinds of answer claims (world fact, "no information", advice, clarification)'),
    'CLARIFICATION_RULES': (f'{ENGINE}.evidence.clarifications', 'INSTRUCTIONS',
                            'A question back to the user is not a factual claim'),
    'GENERATION_RULES': (f'{ENGINE}.evidence.multiturn_generation', 'INSTRUCTIONS',
                         'Core rules of steps 6 and 7 (one shared text; MESEC swaps in its E12 sentence)'),
    'B1_B2_ADVISORY_BLOCK': ('integration.unified_classification', 'ADVISORY_RULES',
                             'Only for B1/B2: extra evidence block, added at the end of steps 3, 4, 6 and 7'),
}

# One entry per LLM prompt, in run order.
# opening = first words of the sent prompt (checked by the test); built_by = where the step's own text is written.
STEPS = [
    dict(name='STEP1_UNDERSTAND_REQUEST', decides='The user need of this turn (pronouns, earlier constraints, corrections)',
         labels='none (all later steps judge against this need)', example='1_multiturn_information_need.txt',
         opening='Resolve ONLY the intended information need of the designated target question',
         built_by=[f'{MESEC}.resolver:resolve_information_need', f'{MESEC}.prompts:RESOLVER_INTRO',
                   f'{MESEC}.prompts:RESOLVER_CORE_RULE', f'{MESEC}.prompts:RESOLVER_RULES'],
         shared=['REWRITE_HINT_RULES']),
    dict(name='STEP2_LIST_NEEDED_FACTS', decides='The essential facts an answer needs, with exact quotes from the reference records',
         labels='none (input to steps 3-7)', example='2_staged_fact_map.txt',
         opening='Identify ONLY essential aspects needed to answer the question.',
         built_by=[f'{ENGINE}.evidence.fact_map:build_fact_map'],
         shared=['HISTORY_EXPOSURE_RULES', 'REWRITE_HINT_RULES', 'DOCUMENT_TEXT_GUIDE']),
    dict(name='STEP3_TRACE_FACTS', decides='For each needed fact: in the index? in the top 20? in the 5 passages given to the generator?',
         labels='input to E4/E7/E8 reasoning (in mtRAG those labels come from code rules on document counts)', example='3_staged_fact_trace.txt',
         opening='Trace the SAME essential question aspects in indexed chunks, initial retrieval and actual generator input.',
         built_by=[f'{ENGINE}.evidence.fact_map:trace_facts'],
         shared=['HISTORY_EXPOSURE_RULES', 'REWRITE_HINT_RULES', 'DOCUMENT_TEXT_GUIDE', 'B1_B2_ADVISORY_BLOCK']),
    dict(name='STEP4_JUDGE_RETRIEVAL_E5_E6', decides='Did retrieval bring low-relevance or off-topic passages?',
         labels='E5, E6', example='4_staged_retrieval.txt', opening='Assess ONLY retrieval.',
         built_by=[f'{ENGINE}.pipeline.staged:assess_stage', f'{MESEC}.prompts:E5_MT', f'{MESEC}.prompts:E6_MT'],
         shared=['HISTORY_EXPOSURE_RULES', 'REWRITE_HINT_RULES', 'DOCUMENT_TEXT_GUIDE', 'B1_B2_ADVISORY_BLOCK']),
    dict(name='STEP5_FIND_CLAIM_SOURCES', decides='Split the answer into claims and propose the passage each claim came from',
         labels='none (input to steps 6-7)', example='5_staged_answer_sources.txt',
         opening='Map the provenance of the EXISTING RAG answer before any failure classification.',
         built_by=[f'{ENGINE}.evidence.answer_provenance:map_answer_sources'],
         shared=['HISTORY_EXPOSURE_RULES', 'REWRITE_HINT_RULES', 'CLAIM_TYPE_RULES']),
    dict(name='STEP6_JUDGE_CLAIMS_E10_E13_E14', decides='Per claim: supported, invented, misapplied, or answering another need?',
         labels='E10, E13, E14 (final label set by code rules from the per-claim verdicts)', example='6_staged_generation_claim_batch.txt',
         opening='MULTI-TURN RETROSPECTIVE CONTEXT (classification only).',
         built_by=[f'{ENGINE}.evidence.multiturn_generation:_claim_prompt', f'{MESEC}.prompts:STEP6_7_E12_RULE_MESEC_TEXT'],
         shared=['GENERATION_RULES', 'HISTORY_EXPOSURE_RULES', 'CLARIFICATION_RULES', 'REWRITE_HINT_RULES',
                 'CLAIM_TYPE_RULES', 'B1_B2_ADVISORY_BLOCK']),
    dict(name='STEP7_JUDGE_WHOLE_ANSWER_E11_E12_E15_E16', decides='Whole answer: missing parts, outside knowledge, wrong time order, wrong numbers',
         labels='E11, E12, E15, E16', example='7_staged_generation_coverage.txt',
         opening='MULTI-TURN RETROSPECTIVE CONTEXT (classification only).',
         built_by=[f'{ENGINE}.evidence.multiturn_generation:assess_batched_generation',
                   f'{MESEC}.prompts:STEP6_7_E12_RULE_MESEC_TEXT', f'{MESEC}.prompts:E12_EXTENDED'],
         shared=['GENERATION_RULES', 'HISTORY_EXPOSURE_RULES', 'CLARIFICATION_RULES', 'REWRITE_HINT_RULES',
                 'CLAIM_TYPE_RULES', 'B1_B2_ADVISORY_BLOCK']),
    dict(name='STEP8_FINAL_CHECK_E9_PARTIAL', decides='On partly answerable turns: did the answer state the unavailable part as fact?',
         labels='E9', example=None, opening=None,
         built_by=[f'{MESEC}.finalize:e9_prompt', f'{MESEC}.prompts:E9_PARTIAL_PROMPT'], shared=[]),
    dict(name='STEP9_FINAL_CHECK_E12_COVERAGE', decides='Did the answer leave out a key point that a given passage states?',
         labels='E12', example=None, opening=None,
         built_by=[f'{MESEC}.finalize:e12_prompt', f'{MESEC}.prompts:E12_COVERAGE_PROMPT'], shared=[]),
    dict(name='EXTRA_CHECK_DID_ANSWER_ABSTAIN', decides='Did the answer decline? Only asked when a code rule cannot tell',
         labels='input to E9', example=None, opening='E9 RESPONSE BEHAVIOR',
         built_by=[f'{ENGINE}.answerability.assessor:construct_prompt'], shared=[]),
]


# Not sent in our runs: STEP7_E12_OMISSION_*_TEXT goes only into the unbatched generation prompt
# (pipeline/staged.py), and every reported MESEC run uses claim batches (--claim-batch-size 4 or 8; 0 = unbatched, never used for results).


def resolve(ref):
    """'module:attribute' or a SHARED_PARTS name -> the real object."""
    if ref in SHARED_PARTS:
        module, attribute, _ = SHARED_PARTS[ref]
    else:
        module, attribute = ref.split(':')
    if module.startswith('integration.'):
        import sys
        from pathlib import Path
        path = str(Path(__file__).resolve().parents[3] / 'question_generation/b2_dynamic_method')
        if path not in sys.path:
            sys.path.insert(0, path)
    return getattr(importlib.import_module(module), attribute)


def text():
    out = ['MESEC prompts, in run order', '']
    for i, s in enumerate(STEPS, 1):
        out += [f"{s['name']}", f"  decides: {s['decides']}", f"  labels:  {s['labels']}",
                '  written in: ' + ', '.join(r.replace('error_classification.', '') for r in s['built_by'])]
        if s['shared']:
            out.append('  + shared parts: ' + ', '.join(s['shared']))
        out.append('')
    out += ['Shared parts', '']
    out += [f'{k}: {p}  [{m.replace("error_classification.", "")}:{a}]' for k, (m, a, p) in SHARED_PARTS.items()]
    return '\n'.join(out)


if __name__ == '__main__':
    print(text())
