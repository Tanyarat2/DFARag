"""Readable entry point to the shared, evidence-first classification engine."""
from typing import Any, Protocol

from error_classification.evidence_staged_method.pipeline.classifier import FailureClassifier
from error_classification.evidence_staged_method.pipeline.staged import StagedFailureClassifier

from error_classification.evidence_staged_method.reporting.result import ClassificationResult
from error_classification.evidence_staged_method.evidence.preparation import prepare_classification_evidence
from error_classification.evidence_staged_method.data.input_record import InputRecord


class ClassificationModel(Protocol):
    """Model interface; callers can supply an API runner or an offline stub."""

    model: str

    def ask_json(self, **kwargs: Any) -> dict[str, Any]: ...


class EvidenceFirstFailureClassifier:
    """Classify all four stages using the existing prompts and evidence checks.

    The engine owns proposing, validating, and optionally reviewing findings.
    This class connects InputRecord to that workflow without copying its policy.
    """

    def __init__(
        self,
        model: ClassificationModel,
        *,
        max_passes: int = 2,
        max_failures: int = 16,
        engine: str = 'staged',
        verify_claims: bool = False,
        official_ragchecker: bool = False,
        generation_phase2: bool = False,
        simple_e10_e13: bool = False,
        preserve_trace_evidence: bool = False,
        c11_retrieval: bool = False,
        e10_conversion_guard: bool = False,
        unanswerable_shortcut: bool = False,
        compact_primary_prompt: bool = False,
        compact_generation_prompt: bool = False,
        chunking_anchor_rule: bool = False,
        e7_document_rule: bool = False,
    ) -> None:
        self.model_name = model.model
        if type(e10_conversion_guard) is not bool or (e10_conversion_guard and engine != 'staged'):
            raise ValueError('e10_conversion_guard must be boolean and requires engine=staged')
        if e10_conversion_guard and simple_e10_e13:
            raise ValueError('Evaluate e10_conversion_guard separately from simple_e10_e13')
        if type(c11_retrieval) is not bool or (c11_retrieval and engine != 'staged'):
            raise ValueError('c11_retrieval must be boolean and requires engine=staged')
        if type(preserve_trace_evidence) is not bool or (preserve_trace_evidence and engine != "staged"):
            raise ValueError("preserve_trace_evidence must be boolean and requires engine=staged")
        if type(simple_e10_e13) is not bool or (simple_e10_e13 and engine != 'staged'):
            raise ValueError('simple_e10_e13 must be boolean and requires engine=staged')
        if simple_e10_e13 and verify_claims:
            raise ValueError('simple_e10_e13 must not add duplicate verify_claims')
        if type(generation_phase2) is not bool or (generation_phase2 and engine != 'staged'):
            raise ValueError('generation_phase2 must be boolean and requires engine=staged when enabled')
        if type(unanswerable_shortcut) is not bool or (unanswerable_shortcut and engine != 'staged'):
            raise ValueError('unanswerable_shortcut must be boolean and requires engine=staged')
        for name, value in (('compact_primary_prompt', compact_primary_prompt), ('compact_generation_prompt', compact_generation_prompt),
                            ('chunking_anchor_rule', chunking_anchor_rule), ('e7_document_rule', e7_document_rule)):
            if type(value) is not bool or (value and engine != 'staged'):
                raise ValueError(name + ' must be boolean and requires engine=staged')
        if engine not in ('legacy','staged'):
            raise ValueError('engine must be legacy or staged')
        if type(verify_claims) is not bool or (verify_claims and engine != 'staged'):
            raise ValueError('verify_claims must be boolean and requires engine=staged when enabled')
        if type(official_ragchecker) is not bool or (official_ragchecker and engine != 'staged'):
            raise ValueError('official_ragchecker must be boolean and requires engine=staged when enabled')
        if official_ragchecker and verify_claims:
            raise ValueError('Choose official_ragchecker or custom verify_claims, not both')
        engine_type=StagedFailureClassifier if engine=='staged' else FailureClassifier
        self.engine = engine_type(
            model, max_passes=max_passes, max_failures=max_failures,
            **({'verify_claims':verify_claims,'official_ragchecker':official_ragchecker,
                'generation_phase2':generation_phase2,'simple_e10_e13':simple_e10_e13,'preserve_trace_evidence':preserve_trace_evidence,
                'c11_retrieval':c11_retrieval,
                **({'e10_conversion_guard':True} if e10_conversion_guard else {}),
                **({'unanswerable_shortcut':True} if unanswerable_shortcut else {}),
                **({'compact_primary_prompt':True} if compact_primary_prompt else {}),
                **({'compact_generation_prompt':True} if compact_generation_prompt else {}),
                **({'chunking_anchor_rule':True} if chunking_anchor_rule else {}),
                **({'e7_document_rule':True} if e7_document_rule else {})} if engine=='staged' else {})
        )

    def classify_record(self, record: InputRecord) -> ClassificationResult:
        """Evaluate one original answer and retain its prediction and audit."""
        evidence = prepare_classification_evidence(record)
        prediction, audit = self.engine.classify(evidence)
        return ClassificationResult(
            query_id=record.query_id,
            classifier_model=self.model_name,
            prediction=prediction,
            audit=audit,
        )
