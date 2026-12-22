"""Independent validation boundary. Semantic review is explicitly mocked in this milestone."""
from dataclasses import dataclass
from typing import Protocol

from module_a import analyzer as a
from .contracts import POLICY, active, checked, cost_units


@dataclass(frozen=True)
class Eligible:
    candidate_id: str
    question: str
    probe_type: str
    target_ids: tuple
    hypothesis_ids: tuple
    distinguished_pairs: tuple
    verifiable: bool
    unsettled: bool
    cost: int


class JointSelector(Protocol):
    """Future registered static selector may compare coverage/complementarity/redundancy."""
    def select(self, eligible: tuple[Eligible, ...], budget: int) -> tuple[str, ...]: ...


class IndependentReviewer(Protocol):
    def assess(self, candidate, permitted_context) -> bytes: ...


def rank(eligible):
    return sorted(eligible, key=lambda c: (-len(c.distinguished_pairs), -int(c.verifiable),
                                           -int(c.unsettled), c.cost, c.candidate_id))


def ledger(candidate, catalog):
    rows = []
    q = candidate["question"]
    a.require(set(candidate["evidence_refs"]) <= catalog.keys(), "unknown_evidence_ref")
    for item in candidate["origins"]:
        value = item["value"]
        a.require(value in q, "value_outside_question")
        refs = item["source_refs"]
        a.require(set(refs) <= catalog.keys(), "unknown_origin")
        if item["use"] == "premise":
            a.require(any(catalog[r]["stage"] not in {"a0", "response"} for r in refs),
                      "unconfirmed_premise")
        for ref in refs:
            source = catalog[ref]
            data, needle = source["text"].encode(), value.encode()
            start = data.find(needle)
            a.require(start >= 0, "value_outside_source")
            while start >= 0:
                rows.append({"value": value, "ref": ref, **{k:v for k,v in source.items() if k != "text"},
                             "start_byte": start, "end_byte": start+len(needle),
                             "status": {"premise":"established","reported":"reported","questioned":"uncertain"}[item["use"]]})
                start = data.find(needle, start+1)
    return rows


def assess(candidate_id, candidate, state, catalog, repeated, review_raw):
    """The controller obtains review_raw via a separate, trusted synthetic review channel."""
    families = active(state)
    predictions = {p["hypothesis_id"]: p["observation"] for p in candidate["predictions"]}
    a.require(len(candidate["predictions"]) == len(families) and predictions.keys() == families,
              "incomplete_matrix")
    a.require(set(candidate["hypothesis_ids"]) <= families, "invalid_hypothesis_ref")
    a.require(set(candidate["target_ids"]) <= set(state["original_targets"]), "invalid_target_ref")
    a.require(a.normalized(candidate["question"]).casefold() not in repeated, "redundant_question")
    # Exact copies in an authenticated observation/trace may contain label-like text.
    # The model-authored question and descriptions must remain diagnostic.
    for s in [candidate["question"], candidate["information_need"],
              *(v for row in candidate["predictions"] for v in row.values())]:
        a.check_authored(s)
    if candidate["probe_type"] == "reference_history":
        cited = set(candidate["evidence_refs"]) | {r for o in candidate["origins"] for r in o["source_refs"]}
        a.require(any(r in catalog and catalog[r]["stage"] == "H" for r in cited), "missing_history_anchor")
    review = checked("review", review_raw)
    a.require(review["candidate_id"] == candidate_id, "review_binding_mismatch")
    a.require(all(review[k] for k in POLICY["validation"]["required"]), "semantic_gate_failure")
    declared = {(entry["value"], entry["use"]) for entry in candidate["origins"]}
    recognized = {(entry["value"], entry["use"]) for entry in review["value_uses"]}
    a.require(declared == recognized, "independent_value_inventory_mismatch")
    origins = ledger(candidate, catalog)
    pairs = set()
    for x, y in review["pairs"]:
        a.require(x in families and y in families and x != y, "invalid_review_pair")
        a.require(predictions[x] != predictions[y], "identical_predictions")
        pair = tuple(sorted((x,y)))
        a.require(pair not in pairs, "duplicate_review_pair")
        pairs.add(pair)
    a.require(pairs, "no_distinction")
    result = Eligible(candidate_id, candidate["question"], candidate["probe_type"],
                      tuple(candidate["target_ids"]), tuple(candidate["hypothesis_ids"]), tuple(sorted(pairs)),
                      review["independently_verifiable"], review["unsettled"],
                      cost_units(candidate["question"], candidate["probe_type"], synthetic=True))
    return result, origins
