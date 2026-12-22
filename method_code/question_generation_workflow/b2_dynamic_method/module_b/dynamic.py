"""Offline B2 state machine: plan, independently review, then accept a supplied observation."""
from collections import Counter
from copy import deepcopy
from dataclasses import asdict, dataclass
from functools import wraps
from hashlib import sha256
from jsonschema import Draft202012Validator

from module_a import analyzer as a
from .contracts import (VALIDATORS, Original, Settings, _request, active, candidate_batch, checked,
                        fingerprint, initial_request, sources)
from .validation import assess, rank


DYNAMIC_REVISION = "b2-offline-controls-v2"
STOP_SCHEMA = {
    "type": "object", "additionalProperties": False,
    "required": ["state_sha256", "reason", "evidence_refs"],
    "properties": {
        "state_sha256": {"type": "string", "pattern": "^[a-f0-9]{64}$"},
        "reason": {"enum": ["diagnostic_evidence_sufficient", "no_unresolved_information_need",
                              "redundant_remaining_questions", "insufficient_permitted_context"]},
        "evidence_refs": {"type": "array", "uniqueItems": True,
                          "items": {"type": "string", "minLength": 1}},
    },
}
STOP_VALIDATOR = Draft202012Validator(STOP_SCHEMA)


def question_key(text):
    """Ignore terminal sentence punctuation, retaining internal SQL/numeric syntax."""
    return a.normalized(text).casefold().rstrip("?!. ")


@dataclass(frozen=True)
class Owner:
    dataset: str
    parent_case_id: str
    parent_snapshot_id: str
    parent_snapshot_sha256: str
    condition_id: str
    variant: str
    run_id: str
    repeat_index: int


def transition(method):
    @wraps(method)
    def guarded(self, *args, **kwargs):
        if self._terminal:
            return deepcopy(self._terminal)
        try:
            return method(self, *args, **kwargs)
        except a.OverLimit as e:
            return self._stop("input_over_limit", "byte_limit", measured=e.size, limit=e.limit)
        except a.Invalid as e:
            return self._stop("invalid_" + method.__name__, str(e))
    return guarded


class SyntheticB2:
    """One controller per run/repeat. No executor, model client or retry path."""
    def __init__(self, original: Original, owner: Owner, *, budget=2, settings=Settings(), limit=131072):
        s = original.snapshot
        a.check_schema(VALIDATORS["observation"].evolve(
            schema=VALIDATORS["observation"].schema["properties"]["owner"]), asdict(owner), "owner")
        a.require((owner.dataset, owner.parent_case_id, owner.parent_snapshot_id, owner.parent_snapshot_sha256)
                  == (s.dataset, s.case_id, s.snapshot_id, s.snapshot_sha256), "parent_mismatch")
        a.require(type(budget) is int and 0 <= budget <= 3, "invalid_budget")
        settings.wire()
        self._original, self._owner, self._settings, self._limit = original, owner, settings, limit
        self._budget = budget
        self._state = original.state()
        self._history, self._audit = [], []
        self._phase, self._terminal = "ready", None
        self._selected = None

    @property
    def original(self):
        return self._original

    @property
    def owner(self):
        return self._owner

    @property
    def settings(self):
        return self._settings

    @property
    def budget(self):
        return self._budget

    @property
    def step(self):
        return len(self._history) + 1

    @property
    def state(self):
        return deepcopy({**self._state, "observations": self._history,
                         "asked_questions": [e["question"] for e in self._history],
                         "remaining_budget": self.budget-len(self._history),
                         "corpus_coverage": "unresolved"})

    @property
    def audit(self):
        return deepcopy(self._audit)

    @property
    def diagnostic_state(self):
        """Controller-only view; selection rationales never enter planner requests."""
        trace = a.parse(self.original.trace)
        investigated = {target for row in self._audit if "observed_target_ids" in row
                        for target in row["observed_target_ids"]}
        return deepcopy({
            "hypotheses": self._state["hypotheses"],
            "hypothesis_interpretation": "tentative_diagnostic_families_not_confirmed_failure_labels",
            "investigated_target_ids": sorted(investigated),
            "unresolved_target_ids": sorted(set(self._state["original_targets"]) -
                                            set(self._state["potentially_addressed"])),
            "potentially_addressed_is_not_verified_resolution": True,
            "original_user_context": [t for t in trace["H"] or [] if t["role"] == "user"],
            "observed_assistant_turns": [t for t in trace["H"] or [] if t["role"] == "assistant"],
            "actual_original_rag_history": {"status": "not_encoded_in_trace_H", "turns": None},
            "diagnostic_history": self._history,
            "diagnostic_responses_are_unverified_claims": True,
        })

    @property
    def stopping_state_sha256(self):
        """Bind trusted stopping review to this run, accepted history and state."""
        return a.digest([asdict(self.owner), self.state])

    def _stop(self, status, reason, **details):
        self._terminal = {"status": status, "reason": reason, "step": self.step,
                          "condition": self.owner.condition_id, "retries": 0,
                          "used_questions": len(self._history),
                          "unused_questions": self.budget - len(self._history), **details}
        self._audit.append(deepcopy(self._terminal))
        return deepcopy(self._terminal)

    @transition
    def request(self, step):
        a.require(self._phase == "ready" and type(step) is int and step == self.step, "invalid_sequence")
        if step > self.budget:
            return self._stop("budget_exhausted", "budget_exhausted")
        if not self._state["original_targets"]:
            return self._stop("no_eligible_candidate", "no_unresolved_targets")
        if len(active(self._state)) < 2:
            return self._stop("no_eligible_candidate", "insufficient_active_hypotheses")
        raw = (initial_request(self.original, self.settings, self._limit) if step == 1 else
               _request(self.original, self._state, self._history, self.settings, self._limit))
        self._request_hash = sha256(raw).hexdigest()
        self._phase = "requested"
        self._audit.append({"step": step, "request_sha256": self._request_hash,
                            "analysis_sha256": sha256(self.original.analysis).hexdigest(),
                            "history_sha256": a.digest(self._history), "settings": asdict(self.settings),
                            "freeze": fingerprint(), "owner": asdict(self.owner),
                            "dynamic_revision": DYNAMIC_REVISION,
                            "stop_schema_sha256": a.digest(STOP_SCHEMA)})
        return {"status": "dry_run_ready", "request_bytes": raw, "request_sha256": self._request_hash,
                "retries": 0}

    @transition
    def propose(self, raw, request_sha256):
        a.require(self._phase == "requested" and self._request_hash == request_sha256, "request_mismatch")
        records = candidate_batch(raw, owner=asdict(self.owner), request_sha256=request_sha256,
                                  step=self.step, synthetic=True)
        self._records = records
        self._phase = "proposed"
        self._audit.append({"step": self.step, "batch_sha256": sha256(raw).hexdigest(),
                            "candidates": deepcopy(list(records.values()))})
        return {"status": "awaiting_independent_review", "candidates": deepcopy(list(records.values())),
                "retries": 0}

    @transition
    def select(self, reviews):
        a.require(self._phase == "proposed", "invalid_sequence")
        a.require(isinstance(reviews, dict) and reviews.keys() <= self._records.keys(), "review_set_mismatch")
        catalog = sources(a.parse(self.original.trace), self._history)
        texts = [r["draft"]["question"] for r in self._records.values()]
        counts = Counter(question_key(s) for s in texts)
        repeated = {s for s,n in counts.items() if n > 1}
        repeated.update(question_key(e["question"]) for e in self._history)
        # Shared static validation stays byte-for-byte unchanged. Supply its existing
        # exact-match gate with this dynamic run's punctuation-equivalent repeats.
        repeated = {a.normalized(s).casefold() for s in texts if question_key(s) in repeated}
        eligible, gates = [], {}
        for cid, record in self._records.items():
            try:
                a.require(cid in reviews, "missing_independent_review")
                item, origins = assess(cid, record["draft"], self._state, catalog, repeated, reviews[cid])
                eligible.append(item)
                gates[cid] = {"result": "pass", "origins": origins, "attributes": asdict(item)}
            except a.Invalid as e:
                gates[cid] = {"result": "reject", "reason": str(e)}
        ordered = rank(eligible)
        self._audit.append({"step": self.step, "independent_mock_gates": gates,
                            "ranking": [e.candidate_id for e in ordered],
                            "review_sha256": {cid: sha256(raw).hexdigest() for cid,raw in reviews.items()
                                              if isinstance(raw, bytes)}})
        if not ordered:
            distinction = any(g.get("reason") in {"no_distinction","identical_predictions"} for g in gates.values())
            reason = "no_distinguishable_candidate" if distinction else "provenance_or_gate_failure"
            return self._stop("no_eligible_candidate", reason)
        self._selected = self._records[ordered[0].candidate_id]
        self._phase = "awaiting_observation"
        return {"status": "selected_mock", "candidate": deepcopy(self._selected),
                "dispatches": 0, "retries": 0}

    @transition
    def stop(self, raw, *, receipt_sha256):
        """Accept a trusted OFFLINE review, not a generator-authored stop or new call.

        The review's semantic sufficiency is supplied, not inferred from gold or
        response keywords. A reviewed stop applies only to the adaptive arm.
        """
        a.require(self.owner.condition_id == "B2-adaptive", "adaptive_stop_only")
        a.require(self._phase == "ready", "invalid_sequence")
        try:
            review = a.parse(raw)
        except (ValueError, RecursionError, OverflowError):
            raise a.Invalid("invalid_json") from None
        a.check_schema(STOP_VALIDATOR, review, "stop")
        a.require(sha256(raw).hexdigest() == receipt_sha256, "stop_receipt_mismatch")
        a.require(review["state_sha256"] == self.stopping_state_sha256, "stop_state_mismatch")
        reason = review["reason"]
        catalog = sources(a.parse(self.original.trace), self._history)
        a.require(set(review["evidence_refs"]) <= catalog.keys(), "unknown_stop_evidence")
        if reason in {"diagnostic_evidence_sufficient", "no_unresolved_information_need"}:
            a.require(bool(self._history) and bool(self._state["original_targets"]) and
                      set(self._state["original_targets"]) <= set(self._state["potentially_addressed"]),
                      "unresolved_stop_targets")
            observed = {e["observation_id"] for e in self._history if e["status"] == "observed"}
            a.require(bool(review["evidence_refs"]) and all(catalog[r]["observation_id"] in observed
                      for r in review["evidence_refs"]), "unobserved_stop_evidence")
        self._audit.append({"step": self.step, "independent_mock_stop_review": review,
                            "review_sha256": receipt_sha256})
        return self._stop("stopped_early", reason)

    @transition
    def observe(self, raw, *, receipt_sha256, update_raw):
        a.require(self._phase == "awaiting_observation", "invalid_sequence")
        event = checked("observation", raw)
        a.require(sha256(raw).hexdigest() == receipt_sha256, "observation_receipt_mismatch")
        a.require(event["owner"] == asdict(self.owner), "observation_owner_mismatch")
        chosen = self._selected
        a.require(event["sequence"] == self.step and event["question_id"] == chosen["candidate_id"]
                  and event["question"] == chosen["draft"]["question"]
                  and event["probe_type"] == chosen["draft"]["probe_type"]
                  and event["context_policy"] == chosen["context_policy"], "observation_selection_mismatch")
        alias = "obs-" + str(self.step)
        public = observation_projection(event, alias)
        update = checked("update", update_raw)
        a.require(update["observation_sha256"] == receipt_sha256, "update_binding_mismatch")
        new_state = deepcopy(self._state)
        evidence = sources(a.parse(self.original.trace), [public])
        current = {k for k in evidence if k.startswith(alias + "/")}
        changed = set()
        for change in update["changes"]:
            family = change["family"]
            a.require(family in new_state["hypotheses"] and family not in changed, "invalid_state_update")
            a.require(set(change["evidence_refs"]) <= current and event["status"] != "failed",
                      "unobserved_state_update")
            changed.add(family)
            new_state["hypotheses"][family] = change["state"]
        addressed = update["potentially_addressed"]
        a.require(set(addressed) <= set(chosen["draft"]["target_ids"]) and
                  (not addressed or (current and event["status"] != "failed")), "invalid_target_update")
        new_state["potentially_addressed"] = sorted(set(new_state["potentially_addressed"]) | set(addressed))
        # Commit only after every check. Predictions, ranks and review rationales stay in custody.
        self._audit.append({"step": self.step, "question_id": event["question_id"],
                            "observation_sha256": receipt_sha256, "mock_update": update,
                            "observed_target_ids": chosen["draft"]["target_ids"],
                            "execution_provenance": {"owner": event["owner"],
                                "sequence": event["sequence"], "source": "diagnostic_execution",
                                "original_evidence_replaced": False}})
        self._history.append(public)
        self._state, self._phase = new_state, "ready"
        return {"status": "observation_recorded", "remaining_budget": self.budget-len(self._history),
                "retries": 0}


def observation_projection(event, alias):
    statuses = {"completed": "observed", "incomplete": "partial", "failed": "failed"}
    a.require(event["status"] == statuses[event["execution_status"]], "execution_status_conflict")
    if event["status"] == "observed":
        a.require(event["response"] is not None, "missing_response")
    if event["status"] == "failed":
        a.require(event["response"] is None, "failed_response")
    for field, status, present in [("q_ret","q_ret_status",{"recorded"}),
                                  ("R0","r0_status",{"recorded","partial"}),
                                  ("C0","c0_status",{"verified"})]:
        a.require((event[field] is not None) == (event[status] in present), "status_payload_mismatch")
    for field, order in (("R0","rank"), ("C0","ordinal")):
        for i, row in enumerate(event[field] or [],1):
            a.require(row[order] == i, "invalid_occurrence")
    public = {k: v for k,v in event.items() if k not in {"owner","question_id","sequence"}}
    public["observation_id"] = alias
    # Local source handles must identify this observation, never another interaction.
    catalog = sources({"q0":"","a0":"","H":[],"R0":[],"C0":[]}, [public])
    for mention in event["reported_values"] + event["reported_claims"]:
        ref = alias + "/" + mention["source_ref"]
        a.require(ref in catalog and mention["text"] in catalog[ref]["text"], "ungrounded_observation")
    return public


def no_eligible_counts(runs):
    """Count observed terminal outcomes; no implied successes or unused budget slots."""
    counts = Counter((e["condition"], e["step"], e["reason"]) for run in runs for e in run.audit
                     if e.get("status") == "no_eligible_candidate")
    return [{"condition":condition, "step":step, "reason":reason, "count":n}
            for (condition,step,reason),n in sorted(counts.items())]
