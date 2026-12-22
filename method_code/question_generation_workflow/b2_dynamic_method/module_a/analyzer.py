"""Offline, single-attempt validation of a supplied Trace-First Analyzer response."""
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
import unicodedata

from jsonschema import Draft202012Validator


class OverLimit(ValueError):
    def __init__(self, size, limit):
        self.size = size
        self.limit = limit


class Invalid(ValueError):
    """Only fixed reason codes may cross the failure boundary."""


def require(condition, code):
    if not condition:
        raise Invalid(code)


def serialize(value):
    """Deterministic UTF-8 for this projection (ASCII keys, no floats)."""
    return json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True,
                      separators=(",", ":")).encode("utf-8")


def digest(value):
    return hashlib.sha256(serialize(value)).hexdigest()


def stable_id(kind, anchor):
    """Snapshot-local ID from a type and a reproducible source anchor."""
    return kind + "-" + digest([kind, anchor])[:32]


def parse(raw):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            require(key not in result, "duplicate_json_key")
            result[key] = value
        return result

    def invalid_number(_):
        raise Invalid("invalid_number")

    require(isinstance(raw, bytes), "expected_json_bytes")
    value = json.loads(raw.decode("utf-8"), object_pairs_hook=unique,
                       parse_constant=invalid_number, parse_float=invalid_number)
    serialize(value)  # Reject unpaired UTF-16 surrogates, including in unused fields.
    return value


def validator(name):
    schema = json.loads(Path(__file__).with_name(name + ".schema.json").read_bytes())
    Draft202012Validator.check_schema(schema)
    return Draft202012Validator(schema)


INPUT = validator("input")
RESULT = validator("output")
ANALYSIS = Draft202012Validator({"$ref": "#/$defs/analysis", "$defs": RESULT.schema["$defs"]})


@dataclass(frozen=True)
class SnapshotBinding:
    """Trusted release receipt from custody, independently of the supplied envelope."""
    dataset: str
    case_id: str
    snapshot_id: str
    snapshot_sha256: str
    eligibility_status: str
    trace_sha256: str


def check_schema(schema, value, phase):
    def extra_field(error):
        return error.validator == "additionalProperties" or any(extra_field(e) for e in error.context)

    for error in schema.iter_errors(value):
        raise Invalid("prohibited_field" if extra_field(error) else phase + "_schema")


def validate_input(envelope, snapshot, max_input_bytes):
    check_schema(INPUT, envelope, "input")
    trace = envelope["trace"]
    actual = SnapshotBinding(envelope["dataset"], envelope["parent_case_id"],
                             envelope["parent_snapshot_id"], envelope["parent_snapshot_sha256"],
                             envelope["eligibility_status"], digest(trace))
    require(actual == snapshot, "snapshot_binding_mismatch")
    require(type(max_input_bytes) is int and max_input_bytes > 0, "invalid_input_limit")
    size = len(serialize(trace))
    if size > max_input_bytes:
        raise OverLimit(size, max_input_bytes)

    for field, status, present in [
        ("q_ret", "q_ret_status", {"recorded"}), ("H", "history_status", {"recorded"}),
        ("R0", "r0_status", {"recorded", "partial"}), ("C0", "c0_status", {"verified"}),
    ]:
        require((trace[field] is not None) == (trace[status] in present), "status_payload_mismatch")
    if snapshot.eligibility_status == "eligible":
        require(trace["c0_status"] == "verified" and trace["r0_status"] == "recorded"
                and trace["history_status"] == "recorded", "eligibility_conflict")
    for field, order in [("R0", "rank"), ("C0", "ordinal")]:
        for pos, item in enumerate(trace[field] or [], 1):
            require(item[order] == pos, "invalid_stage_order")
    turns = [turn["turn_id"] for turn in trace["H"] or []]
    require(len(set(turns)) == len(turns), "duplicate_turn")
    return trace


QUOTES = str.maketrans({"“": '"', "”": '"', "‘": "'", "’": "'"})
LABEL = re.compile(r"(?<![^\W_])E(?:1[0-6]|[1-9])(?![^\W_])", re.IGNORECASE)


def normalized(text):
    return " ".join(unicodedata.normalize("NFC", text).translate(QUOTES).split())


def checked_span(source, span):
    data = source.encode("utf-8")
    start, end = span["start_byte"], span["end_byte"]
    require(0 <= start < end <= len(data), "span_bounds")
    try:
        original = data[start:end].decode("utf-8")
    except UnicodeDecodeError:
        raise Invalid("span_boundary") from None
    require(normalized(original) and normalized(original) == normalized(span["quote"]),
            "quote_mismatch")
    # Only verbatim source quotes get an exemption from the authored-text scan.
    if original != span["quote"]:
        check_authored(span["quote"])
    return original


def check_authored(text):
    require(not LABEL.search(text), "prohibited_label")


class Evidence:
    def __init__(self, trace):
        self.trace = trace
        self.history = {t["turn_id"]: t["text"] for t in trace["H"] or []}

    def check(self, ref):
        stage = ref["stage"]
        if stage == "H":
            require(ref["turn_id"] in self.history, "unknown_turn")
            source = self.history[ref["turn_id"]]
        elif stage in {"R0", "C0"}:
            is_context = stage == "C0"
            position = ref["ordinal" if is_context else "rank"]
            items = self.trace[stage] or []
            require(1 <= position <= len(items), "unknown_occurrence")
            item = items[position - 1]
            key = "passage_ids" if is_context else "passage_id"
            require(ref[key] == item[key], "passage_mismatch")
            source = item["effective_text" if is_context else "text"]
        else:
            source = self.trace[stage]
        require(source is not None, "unavailable_source")
        if ref["span"] is not None:
            checked_span(source, ref["span"])

    def inspect(self, value):
        """Closed output schema ensures these exemptions occur only in typed spans."""
        if isinstance(value, dict):
            if "stage" in value:
                self.check(value)
                return
            for key, child in value.items():
                if key == "answer_span":
                    checked_span(self.trace["a0"], child)
                else:
                    self.inspect(child)
        elif isinstance(value, list):
            for child in value:
                self.inspect(child)
        elif isinstance(value, str):
            check_authored(value)


def lexical_occurrences(trace, claims):
    """Literal, case-sensitive observations. No support decision uses this function."""
    observations = []
    for claim in claims:
        original = checked_span(trace["a0"], claim["answer_span"])
        for value in claim["lexical_values"]:
            require(value.strip() and value in original, "value_outside_claim")
            for stage in ("R0", "C0"):
                for item in trace[stage] or []:
                    context = stage == "C0"
                    text = item["effective_text" if context else "text"]
                    identity = ({"ordinal": item["ordinal"], "passage_ids": item["passage_ids"]}
                                if context else {"rank": item["rank"], "passage_id": item["passage_id"]})
                    haystack, needle = text.encode("utf-8"), value.encode("utf-8")
                    start = haystack.find(needle)
                    while start >= 0:
                        observations.append({"claim_id": claim["id"], "value": value,
                                             "stage": stage, **identity, "start_byte": start,
                                             "end_byte": start + len(needle)})
                        start = haystack.find(needle, start + 1)
    return observations


def register(items, kind, anchor):
    """Enforce stable IDs and refuse duplicate anchors, including duplicate targets."""
    ids = set()
    for item in items:
        expected = stable_id(kind, anchor(item))
        require(item["id"] == expected, "unstable_id")
        require(expected not in ids, "duplicate_" + kind)
        ids.add(expected)
    return ids


def validate_output(output, trace):
    check_schema(ANALYSIS, output, "output")
    Evidence(trace).inspect(output)
    aspects, claims = output["required_aspects"], output["answer_claims"]
    ambiguities, hypotheses = output["reference_ambiguity"], output["hypotheses"]
    unknowns, targets = output["unknowns"], output["diagnostic_targets"]
    register(aspects, "aspect", lambda a: normalized(a["requirement"]))
    register(claims, "claim", lambda c: [c["answer_span"][k] for k in ("start_byte", "end_byte")])
    register(unknowns, "unknown", lambda u: [u["kind"], normalized(u["description"])])
    register(ambiguities, "ambiguity", lambda a: expression_anchor(a["expression"]))
    target_ids = register(targets, "target",
                          lambda t: [sorted(t["origin_refs"]), normalized(t["description"])])
    families = {h["family"] for h in hypotheses}
    require(len(families) == len(hypotheses), "duplicate_family")
    pending = {a["id"] for a in aspects if a["uncertainty"] != "established"
               or a["addressed"] != "yes"}
    for claim in claims:
        require(all(e["stage"] == "R0" for e in claim["retrieval_observations"]),
                "invalid_retrieval_evidence")
        refs = claim["support_evidence"]
        require(all(e["stage"] == "C0" and e["passage_ids"] for e in refs),
                "invalid_support_evidence")
        if claim["support_status"] != "not_established":
            require(trace["c0_status"] == "verified" and refs, "missing_generator_evidence")
        if claim["support_status"] == "not_established" or trace["c0_status"] != "verified":
            require(claim["uncertainty"] != "established", "uncertainty_required")
        if claim["support_status"] in {"partial", "not_established"} or claim["uncertainty"] != "established":
            pending.add(claim["id"])

    ambiguous = set()
    for item in ambiguities:
        require(item["expression"]["stage"] in {"q0", "H"}, "invalid_reference_source")
        for candidate in item["candidate_referents"]:
            require(all(e["stage"] in {"q0", "H"} for e in candidate["evidence_refs"]),
                    "invalid_referent_evidence")
        index = item["resolved_candidate"]
        if item["resolution"] == "established":
            require(index is not None and index < len(item["candidate_referents"]), "unknown_referent")
        else:
            require(index is None, "uncertain_referent_selected")
            ambiguous.add(item["id"])

    for item in [*hypotheses, *unknowns, *targets]:
        if item["scope"] == "generator_context" and trace["c0_status"] != "verified":
            require(item["uncertainty"] != "established", "unverified_context")
            if "family" in item:
                require(item["state"] in {"open", "unresolved"}, "unverified_context")
    for hypothesis in hypotheses:
        if hypothesis["state"] in {"open", "unresolved"}:
            require(hypothesis["uncertainty"] != "established", "uncertainty_required")
            pending.add(hypothesis["family"])
        else:
            evidence = hypothesis["evidence_refs"]
            require(evidence, "missing_hypothesis_evidence")
            if hypothesis["scope"] == "generator_context":
                require(any(e["stage"] == "C0" for e in evidence), "missing_generator_evidence")

    kinds = {u["kind"] for u in unknowns}
    for missing, kind in [(trace["q_ret"] is None, "retrieval_query"),
                          (trace["C0"] is None, "generator_context"),
                          (trace["H"] is None, "history"),
                          (trace["r0_status"] != "recorded", "retrieval"),
                          (bool(ambiguous), "reference"),
                          (any(c["support_status"] == "not_established" for c in claims), "answer_support")]:
        require(not missing or kind in kinds, "untracked_unknown")
    for unknown in unknowns:
        require(unknown["uncertainty"] != "established", "resolved_unknown")
        pending.add(unknown["id"])
    for target in targets:
        require(set(target["origin_refs"]) <= pending, "invalid_target_origin")
        require(target["uncertainty"] != "established", "resolved_target")
    probe = output["probe_recommendation"]
    require(set(probe["unresolved_target_ids"]) == target_ids, "invalid_probe_targets")
    require(set(probe["uncertainty_refs"]) <= pending | ambiguous, "invalid_uncertainty_ref")
    require(probe["decision"] != "probe_useful" or target_ids, "missing_probe_target")
    return lexical_occurrences(trace, claims)


def expression_anchor(expression):
    span = expression["span"]
    require(span is not None, "missing_expression_span")
    return [expression["stage"], expression.get("turn_id"), span["start_byte"], span["end_byte"]]


def mock_trace_payload(input_json, *, snapshot, max_input_bytes):
    """Exact bytes at the mock worker boundary; parent linkage stays outside."""
    trace = validate_input(parse(input_json), snapshot, max_input_bytes)
    return serialize(trace)


def analyze(input_json, *, snapshot, supplied_output_json, max_input_bytes):
    """Shared B1-AC/B2 mock boundary. Returns a single result; never calls a provider."""
    phase = "input"
    try:
        trace = parse(mock_trace_payload(input_json, snapshot=snapshot, max_input_bytes=max_input_bytes))
        phase = "output"
        output = parse(supplied_output_json)
        occurrences = validate_output(output, trace)
        return {"status": "validated_mock", "retries": 0, "analysis": output,
                "lexical_occurrences": occurrences}
    except OverLimit as error:
        return {"status": "input_over_limit", "reason": "input_over_limit", "retries": 0,
                "input_bytes": error.size, "max_input_bytes": error.limit}
    except Invalid as error:
        reason = str(error)
    except (ValueError, UnicodeError, RecursionError, OverflowError):
        reason = "invalid_json"
    return {"status": "invalid_" + phase,
            "reason": reason, "retries": 0}
