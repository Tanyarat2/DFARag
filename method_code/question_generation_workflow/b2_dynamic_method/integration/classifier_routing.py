"""Dataset-scoped classifier selection, independent of question-generation arm.

This adapter never activates staged diagnostics by renaming B1/B2 to b0.
Only the legacy original-case prompt currently consumes the diagnostic interface.
"""
from copy import deepcopy
from dataclasses import asdict,dataclass
from hashlib import sha256
from urllib.parse import urlsplit

from module_a import analyzer as a
from .dynamic_mapper import FinalMapper

KINDS={'single_turn','multi_turn'}
ARMS={'B0','B1','B2'}
# Existing Module A release schema registers these source dataset identities.
# This is a consistency check on explicit release metadata, never a history or
# filename heuristic and never a substitute for the configured routing slot.
SOURCE_DATASET_KINDS={'Dragonball':'single_turn','mtRAG':'multi_turn'}
STAGED_FLAGS={'verify_claims','official_ragchecker','generation_phase2','simple_e10_e13',
              'preserve_trace_evidence','e5_e6_semantics','c11_retrieval','e10_conversion_guard',
              # ours_v2 options (conf/runs/ours_singleturn_frozen_versions.json)
              'unanswerable_shortcut','compact_primary_prompt','compact_generation_prompt',
              'chunking_anchor_rule','e7_document_rule'}


class RoutingError(ValueError):
    pass


class ClassifierSelectionPending(RoutingError):
    pass


class DiagnosticInterfaceUnsupported(RoutingError):
    pass


@dataclass(frozen=True)
class ClassifierProfile:
    engine: str
    model: str
    api_base_url: str | None
    selection: str = 'pending'
    max_passes: int = 2
    max_failures: int = 16
    multiturn: bool = False
    temperature_policy: str = 'send'
    native_method: str = 'b0'
    multiturn_claim_batch_size: int = 4
    staged_flags: tuple = ()

    @classmethod
    def from_dict(cls, value):
        a.require(isinstance(value,dict) and set(value)<=set(cls.__dataclass_fields__),'classifier_profile_fields')
        fields=deepcopy(value)
        flags=fields.get('staged_flags',{})
        a.require(isinstance(flags,dict) and set(flags)<=STAGED_FLAGS and all(type(v) is bool for v in flags.values()),'classifier_stage_options')
        fields['staged_flags']=tuple(sorted(flags.items()))
        result=cls(**fields)
        a.require(result.engine in {'legacy','staged'} and result.selection in {'pending','selected'},'classifier_profile_choice')
        a.require(type(result.max_passes) is int and result.max_passes in (1,2) and
                  type(result.max_failures) is int and 1<=result.max_failures<=16,'classifier_limits')
        a.require(type(result.multiturn) is bool and type(result.multiturn_claim_batch_size) is int and
                  0<=result.multiturn_claim_batch_size<=8,'classifier_context_settings')
        a.require(result.temperature_policy in {'send','omit'} and result.native_method=='b0','shared_native_configuration_required')
        a.require(isinstance(result.model,str) and bool(result.model),'classifier_model_required')
        if result.api_base_url is not None:
            u=urlsplit(result.api_base_url)
            a.require(u.scheme in {'http','https'} and u.hostname and not u.username and not u.password and
                      not u.query and not u.fragment,'classifier_api_url')
        if result.selection=='selected':
            a.require(result.model!='UNSELECTED' and result.api_base_url is not None,'classifier_transport_not_frozen')
        a.require(result.engine=='staged' or not result.multiturn and not result.staged_flags,'legacy_has_no_multiturn_or_staged_options')
        return result

    def public(self):
        result=asdict(self);result['staged_flags']=dict(self.staged_flags)
        return result

    @property
    def fingerprint(self):
        return a.digest(self.public())

    def kwargs(self):
        result=dict(max_passes=self.max_passes,max_failures=self.max_failures,method=self.native_method)
        if self.engine=='staged':
            result.update(multiturn=self.multiturn,multiturn_claim_batch_size=self.multiturn_claim_batch_size,
                          **dict(self.staged_flags))
        return result


@dataclass(frozen=True)
class ClassifierExperiment:
    experiment_id: str
    single_turn: ClassifierProfile
    multi_turn: ClassifierProfile

    @classmethod
    def from_dict(cls,value):
        a.require(isinstance(value,dict) and set(value)=={'experiment_id','single_turn','multi_turn'},'dataset_profiles_required_no_arm_overrides')
        a.require(isinstance(value['experiment_id'],str) and bool(value['experiment_id']),'experiment_id_required')
        single=ClassifierProfile.from_dict(value['single_turn']);multi=ClassifierProfile.from_dict(value['multi_turn'])
        a.require(not single.multiturn,'single_turn_cannot_enable_multiturn')
        return cls(value['experiment_id'],single,multi)


class ClassifierRouter:
    def __init__(self, experiment):
        a.require(isinstance(experiment,ClassifierExperiment),'dataset_profiles_required')
        self.experiment=ClassifierExperiment.from_dict(dict(experiment_id=experiment.experiment_id,
            single_turn=experiment.single_turn.public(),multi_turn=experiment.multi_turn.public()))

    def resolve(self,dataset_kind,arm):
        a.require(dataset_kind in KINDS,'explicit_dataset_kind_required')
        a.require(arm in ARMS,'unknown_question_generation_method')
        return getattr(self.experiment,dataset_kind)

    def blockers(self,dataset_kind,arm):
        profile=self.resolve(dataset_kind,arm);issues=[]
        if profile.selection!='selected':issues.append('classifier_selection_pending')
        if dataset_kind=='multi_turn' and profile.engine=='legacy':
            issues.append('legacy_does_not_implement_the_maintained_multiturn_path')
        if arm!='B0' and profile.engine=='staged':
            issues.append('staged_diagnostic_prompts_catalogs_and_admission_not_supported')
        return issues

    def require_supported(self,dataset_kind,arm):
        profile=self.resolve(dataset_kind,arm)
        if profile.selection!='selected':
            raise ClassifierSelectionPending('Dataset classifier selection is pending; no A/C outcome is assumed.')
        issues=self.blockers(dataset_kind,arm)
        if issues:
            raise DiagnosticInterfaceUnsupported('; '.join(issues)+'; no legacy fallback or staged b0 diagnostic bypass.')
        return profile

    @staticmethod
    def assert_runner(profile,runner):
        a.require(getattr(runner,'model',None)==profile.model,'classifier_runner_model_mismatch')
        a.require(getattr(runner,'temperature_policy',None)==profile.temperature_policy,'classifier_runner_decoding_mismatch')
        connection=getattr(runner,'connection_metadata',{})
        a.require(str(connection.get('api_base_url','')).rstrip('/')==str(profile.api_base_url).rstrip('/'),'classifier_runner_provider_mismatch')

    @staticmethod
    def validate_case_kind(dataset_kind,case):
        metadata=case.get('pipeline_metadata') or {}
        for key in ('dataset_kind','dataset_type'):
            if key in metadata:a.require(metadata[key]==dataset_kind,'dataset_kind_metadata_conflict')

    def classify(self,dataset_kind,arm,case,runner):
        profile=self.require_supported(dataset_kind,arm)
        self.assert_runner(profile,runner)
        from error_classification.evidence_staged_method.data.case_io import without_failure_labels
        prepared=without_failure_labels(deepcopy(case))
        self.validate_case_kind(dataset_kind,prepared)
        if arm=='B0':
            a.require(not any(prepared.get(k) for k in ('subquestions','probe_observations','xie_coverage',
                'dynamic_diagnostic_state','diagnostic_review_findings')),'b0_requires_original_evidence_only')
        from .condition_evidence import condition_receipt
        evidence_receipt=condition_receipt(prepared,arm)
        if profile.engine=='legacy':
            from error_classification.evidence_staged_method.pipeline.classifier import FailureClassifier
            classifier=FailureClassifier(runner,**profile.kwargs())
        else:
            from error_classification.evidence_staged_method.pipeline.staged import StagedFailureClassifier
            classifier=StagedFailureClassifier(runner,**profile.kwargs())
        prediction,audit=classifier.classify(prepared)
        return dict(prediction=prediction,audit=audit,classifier_input=prepared,engine=profile.engine,
            evidence_package=evidence_receipt,
            routing=dict(experiment_id=self.experiment.experiment_id,dataset_kind=dataset_kind,
                question_generation_method=arm,classifier_configuration=profile.public(),
                classifier_configuration_sha256=profile.fingerprint))


class ReviewCapture:
    """Retain validated gold-blind post-reviews for the terminal mapper only."""
    def __init__(self,delegate):
        self.delegate=delegate;self.records=[]
    @property
    def audit(self):return self.delegate.audit
    @property
    def complete(self):return self.delegate.complete
    def candidates(self,*args):return self.delegate.candidates(*args)
    def observation(self,run,event,selected):
        update,review=self.delegate.observation(run,event,selected)
        self.records.append(dict(observation_sha256=sha256(a.serialize(event)).hexdigest(),
                                 review=deepcopy(review)))
        return update,review


class DatasetFinalMapper:
    """Existing dynamic evidence projection, followed by dataset routing."""
    def __init__(self,router,dataset_kind,runner,review_records=()):
        self.router,self.dataset_kind,self.runner=router,dataset_kind,runner
        self.profile=router.require_supported(dataset_kind,'B2')
        router.assert_runner(self.profile,runner)
        self.review_records=review_records

    def prepare(self,run,original_case,receipts,stopping):
        a.require(SOURCE_DATASET_KINDS.get(run.original.snapshot.dataset)==self.dataset_kind,'source_dataset_kind_mismatch')
        self.router.validate_case_kind(self.dataset_kind,original_case)
        return FinalMapper.prepare(run,original_case,receipts,stopping)

    def classify(self,run,original_case,receipts,stopping):
        case=self.prepare(run,original_case,receipts,stopping)
        commitments={r['observation_sha256']:'probe_'+str(i) for i,r in enumerate(receipts,1)}
        findings=[];seen=set()
        for row in self.review_records:
            stamp=row['observation_sha256']
            a.require(stamp in commitments and stamp not in seen,'diagnostic_review_commitment_mismatch')
            from jsonschema import Draft202012Validator
            from .dynamic_review import POST_SCHEMA
            from module_b.contracts import sources
            a.check_schema(Draft202012Validator(POST_SCHEMA),row['review'],'diagnostic_review')
            catalog=sources(a.parse(run.original.trace),run.state['observations'])
            alias='obs-'+commitments[stamp].split('_')[1]+'/'
            for finding in row['review']['findings']:
                ref=finding['source_ref']
                a.require(ref in catalog and ref.startswith(alias) and finding['quote'] in catalog[ref]['text'],
                          'diagnostic_review_source_mismatch')
                a.check_authored(finding['interpretation'])
            seen.add(stamp)
            findings.append(dict(probe_id=commitments[stamp],observation_sha256=stamp,
                epistemic_status='gold_blind_diagnostic_judgment_not_verified_fact_or_failure_label',
                review=deepcopy(row['review'])))
        if findings:case['diagnostic_review_findings']=findings
        return self.router.classify(self.dataset_kind,'B2',case,self.runner)
