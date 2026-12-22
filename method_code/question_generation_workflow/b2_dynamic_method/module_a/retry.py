"""One corrective retry for a Module A reply that failed validation (Dragon Ball development runs).

The retry repeats the original request and adds the model's reply and a short message naming the failed check.
The message holds only the fixed reason code, its explanation and, for a quotation that is not in its cited
field, the item path, stage and quotation the model itself wrote. No label or new trace data is added.
"""
import json

from . import analyzer as a
from .normalize import _Fixer

EXPLAIN = {
    "quote_mismatch": "A quotation is not a continuous piece of the field it cites.",
    "span_bounds": "A quotation is not a continuous piece of the field it cites.",
    "unverified_context": "C0 is not verified, so items with generator_context scope cannot be established, "
                          "and generator_context hypotheses must be open or unresolved.",
    "uncertainty_required": "Claims with not_established support (or any claim without verified C0) and open or "
                            "unresolved hypotheses cannot be established.",
    "missing_generator_evidence": "Without verified C0 every claim's support_status must be not_established "
                                  "with empty support_evidence.",
    "invalid_target_origin": "A target's origin_refs may name only aspects or claims that are not fully settled, "
                             "open or unresolved hypothesis families, or unknowns.",
    "invalid_probe_targets": "unresolved_target_ids must list every diagnostic target ID exactly once.",
    "invalid_uncertainty_ref": "uncertainty_refs may name only unsettled aspects, claims, hypothesis families, "
                               "unknowns or unresolved ambiguities.",
    "untracked_unknown": "Add an unknown for each missing part of the trace (retrieval query, generator context, "
                         "history, incomplete retrieval, unresolved reference, unsupported claim).",
    "invalid_reference_source": "An ambiguous expression must be quoted from q0 or H.",
    "missing_hypothesis_evidence": "A supported or weakened hypothesis must cite evidence.",
    "duplicate_family": "Each hypothesis family may appear only once.",
    "value_outside_claim": "Each lexical value must appear literally inside its claim's answer span.",
    "passage_mismatch": "An R0 citation's rank and passage_id must name the same passage.",
}


def quote_problems(output, trace):
    """Paths of quotations that are not in their cited field, with the stage and quotation the model wrote."""
    fixer, found = _Fixer(trace), []

    def check(source, span, path, stage):
        try:
            a.checked_span(source or "", span)
        except a.Invalid:
            found.append(dict(path=path, stage=stage, quote=span.get("quote")))

    def walk(value, path):
        if isinstance(value, dict):
            if "stage" in value and "span" in value:
                if value["span"]:
                    check(fixer.source(dict(value)), value["span"], path, value["stage"])
                return
            for key, child in value.items():
                if key == "answer_span":
                    check(trace.get("a0"), child, path + ".answer_span", "a0")
                else:
                    walk(child, f"{path}.{key}" if path else key)
        elif isinstance(value, list):
            for i, child in enumerate(value):
                walk(child, f"{path}[{i}]")
    try:
        walk(output, "")
    except (KeyError, TypeError, AttributeError):
        pass
    return found[:5]


def retry_request(request_bytes, reply_bytes, reason, input_json):
    """Wire bytes for the single retry."""
    body = json.loads(request_bytes)
    lines = [f"The controller rejected this analysis: check '{reason}' failed."]
    if reason in EXPLAIN:
        lines.append(EXPLAIN[reason])
    if reason in {"quote_mismatch", "span_bounds"}:
        try:
            problems = quote_problems(json.loads(reply_bytes), a.parse(input_json)["trace"])
        except (ValueError, a.Invalid, KeyError):
            problems = []
        for item in problems:
            lines.append(f"Not found in {item['stage']}: {json.dumps(item['quote'], ensure_ascii=False)} (at {item['path']}).")
    lines.append("Return the complete corrected analysis object. Change only what the check requires.")
    body["messages"] = body["messages"] + [{"role": "assistant", "content": reply_bytes.decode("utf-8", "replace")},
                                           {"role": "user", "content": "\n".join(lines)}]
    return a.serialize(body)
