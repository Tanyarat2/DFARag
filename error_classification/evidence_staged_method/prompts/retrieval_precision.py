"""C11 retrieval-only instructions; E1–E16 taxonomy strings stay unchanged."""
import copy
from .stage_schemas import array, enum, nullable, obj, ref, string

POLICY='c11_retrieval_precision_v1'
INSTRUCTIONS='''
C11 OPT-IN RETRIEVAL EVIDENCE CONTRACT
Evaluate E5 and E6 independently. The essential map and trace are fallible,
oracle-assisted offline proposals, not proof of relevance. Inspect the question
and the actual initial retrieved SET. Do not infer either label from E4, the
gold answer, absent gold IDs, a missing answer detail, or an incorrect RAG answer.
This call does not decide E4, reranking, generation, or primary attribution.

E5 Low Relevance: Retrieved chunks are only loosely or tangentially related to
the user's actual information need. Evaluate topical relevance independently of
answer completeness. Correct-entity/event passages can be relevant but incomplete.
For every saved retrieved passage, record its actual quote, relevance role and
explanation. Identify useful evidence as well as poor evidence. Explain the
material effect on retrieval quality; an isolated irrelevant passage or missing
answer-bearing detail alone is insufficient. No numerical relevance threshold
is prescribed. A mixed set may establish E5 only with a concrete independent
material relevance defect, rather than the coverage gap itself. Preserve unknown
when the trace, set-level inspection or materiality is not established.

E6 Semantic Drift: Retrieved chunks superficially match keywords or concepts but
differ from the actual semantic intent. For each mismatch give the surface match,
an actual question quote and retrieved quote, requested and passage bindings,
the dimension (entity/event/relationship/timeframe/quantity/unit/information_need),
and why that difference materially matters. A missing binding is not a different
binding. Relevant case background which lacks a verdict/date is not automatically
a wrong event or relationship. Preserve ambiguity instead of inventing a mismatch.
Wrong-court, wrong-company or wrong-year material can establish genuine drift
even when other passages are relevant. Merely irrelevant text does not establish
surface-matched drift, and isolated unselected background needs a materiality
explanation. Equivalent names, valid paraphrases and contextual date resolution
are allowed; only the evidence quotations must be literal source text.

E4 and E5 may coexist only for independently evidenced missing coverage and low
relevance. E5 and E6 may coexist only with both proof records and independent_basis
explaining the distinct mechanisms. A single missing-information observation does
not automatically justify multiple labels. Use defect, no_defect or unknown for
each check. Empty proof lists are appropriate for unknown/no_defect. Do not force
a failure or a primary. Existence, contribution to the observed answer, and primacy
are different judgments. This stage has no RAG-answer evidence and must not claim
counterfactual certainty. Record limitations explicitly. Valid quotations and IDs
make a judgment auditable; they do not independently verify its semantic truth.
'''


def response_schema(base,refs):
    result=copy.deepcopy(base);result['name']=POLICY
    checks=result['schema']['properties']['checks']['properties']
    checks['E5']['properties']['relevance_proof']=obj(dict(
        inspected_refs=array(ref(refs)),
        set_relevance=enum(['substantive','low','mixed','unknown']),
        answer_coverage=enum(['complete','incomplete','absent','unknown']),
        useful_refs=array(ref(refs)),poor_refs=array(ref(refs)),
        passage_judgments=array(obj(dict(ref=ref(refs),quote=string(),
            relevance=enum(['direct','relevant_incomplete','low','unknown']),explanation=string()))),
        material_effect=enum(['topical_dilution','wrong_information_need','isolated_distraction','coverage_gap_only','unknown']),
        materiality_reason=string()))
    checks['E6']['properties']['drift_proof']=obj(dict(mismatches=array(obj(dict(
        evidence_ref=ref(refs),question_quote=string(),evidence_quote=string(),
        surface_match=string(),requested_binding=string(),passage_binding=string(),
        dimension=enum(['entity','event','relationship','timeframe','quantity','unit','information_need']),
        binding_relation=enum(['different','missing','unknown']),explanation=string()))),
        material_effect=enum(['wrong_binding_competition','isolated_background','missing_detail_only','unknown']),
        materiality_reason=string()))
    for item in checks.values():item['required']=list(item['properties'])
    result['schema']['properties'].update(independent_basis=nullable(),limitations=array(string()))
    result['schema']['required']=list(result['schema']['properties'])
    return result
