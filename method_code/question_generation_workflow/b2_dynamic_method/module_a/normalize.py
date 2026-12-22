"""Controller-side completion of a model's analysis reply (prompt revision trace-first-v2).

A language model cannot compute SHA-256 IDs or exact UTF-8 byte offsets reliably, so with trace-first-v2 the
model gives placeholder IDs and verbatim quotations, and this code fills in what is mechanical:

  1. Spans: each quotation is located in its cited field; start_byte/end_byte are set to that occurrence
     (the one closest to the model's offset if it occurs more than once). A quotation that differs only in
     whitespace or curly/straight quotation marks is matched the same way. A quotation that is not in the
     field is left unchanged, so the validator still rejects it (quote_mismatch).
  2. R0 citations: if the cited passage_id is in R0 but at another rank, the rank is set to that passage.
  3. IDs: aspect, claim, unknown, ambiguity and target IDs are recomputed with analyzer.stable_id from their
     anchors, and every reference to the model's IDs is rewritten to the new IDs.

Nothing the model judged (statuses, uncertainty, chosen evidence, targets, the probe decision) is changed.
The result still goes through analyzer.analyze, which applies every check unchanged.
"""
import json

from . import analyzer as a

KINDS = {"required_aspects": "aspect", "answer_claims": "claim", "unknowns": "unknown",
         "reference_ambiguity": "ambiguity"}


def _normalized_with_map(text):
    """normalized() of text, plus the UTF-8 byte offset in text of each normalized character (NFC is not applied)."""
    out, starts, ends, offset, pending_space = [], [], [], 0, False
    for char in text:
        size = len(char.encode("utf-8"))
        if char.isspace():
            pending_space = bool(out)
        else:
            if pending_space:
                out.append(" "); starts.append(offset); ends.append(offset)
                pending_space = False
            out.append(char.translate(a.QUOTES)); starts.append(offset); ends.append(offset + size)
        offset += size
    return "".join(out), starts, ends


def locate(source, span):
    """Return span with offsets of the quotation's occurrence in source, or unchanged if it does not occur."""
    if not isinstance(span, dict) or not isinstance(span.get("quote"), str) or not isinstance(source, str):
        return span
    data, quote = source.encode("utf-8"), span["quote"]
    hint = span.get("start_byte") if type(span.get("start_byte")) is int else 0
    found = []
    needle = quote.encode("utf-8")
    if needle:
        start = data.find(needle)
        while start >= 0:
            found.append((start, start + len(needle)))
            start = data.find(needle, start + 1)
    if not found:
        text, starts, ends = _normalized_with_map(source)
        target = a.normalized(quote)
        if target:
            index = text.find(target)
            while index >= 0:
                found.append((starts[index], ends[index + len(target) - 1]))
                index = text.find(target, index + 1)
    if not found:
        return span
    start, end = min(found, key=lambda pair: abs(pair[0] - hint))
    return {**span, "start_byte": start, "end_byte": end}


class _Fixer:
    def __init__(self, trace):
        self.trace = trace
        self.history = {t["turn_id"]: t["text"] for t in trace.get("H") or []}

    def source(self, ref):
        stage = ref.get("stage")
        if stage == "H":
            return self.history.get(ref.get("turn_id"))
        if stage == "R0":
            items = self.trace.get("R0") or []
            by_id = [i for i, item in enumerate(items, 1) if item["passage_id"] == ref.get("passage_id")]
            if len(by_id) == 1 and ref.get("rank") != by_id[0]:
                ref["rank"] = by_id[0]
            rank = ref.get("rank")
            return items[rank - 1]["text"] if type(rank) is int and 1 <= rank <= len(items) else None
        if stage == "C0":
            items = self.trace.get("C0") or []
            ordinal = ref.get("ordinal")
            return items[ordinal - 1]["effective_text"] if type(ordinal) is int and 1 <= ordinal <= len(items) else None
        if stage in {"q0", "a0", "q_ret"}:
            return self.trace.get(stage)
        return None

    def walk(self, value):
        if isinstance(value, dict):
            if "stage" in value and "span" in value:
                source = self.source(value)
                if value["span"] is not None:
                    value["span"] = locate(source, value["span"])
                return
            for key, child in list(value.items()):
                if key == "answer_span":
                    value[key] = locate(self.trace.get("a0"), child)
                else:
                    self.walk(child)
        elif isinstance(value, list):
            for child in value:
                self.walk(child)


def _anchor(kind, item):
    if kind == "aspect":
        return a.normalized(item["requirement"])
    if kind == "claim":
        return [item["answer_span"][k] for k in ("start_byte", "end_byte")]
    if kind == "unknown":
        return [item["kind"], a.normalized(item["description"])]
    if kind == "ambiguity":
        return a.expression_anchor(item["expression"])
    return [sorted(item["origin_refs"]), a.normalized(item["description"])]


def _reassign(items, kind, mapping, duplicates):
    for item in items:
        try:
            new = a.stable_id(kind, _anchor(kind, item))
        except (KeyError, TypeError, a.Invalid):
            continue
        old = item.get("id")
        if isinstance(old, str):
            if old in mapping and mapping[old] != new:
                duplicates.add(old)
            mapping[old] = new
        item["id"] = new


def complete(output, trace):
    """Fill spans and IDs in a parsed analysis object (a fresh copy is returned)."""
    output = json.loads(json.dumps(output))
    if not isinstance(output, dict):
        return output
    _Fixer(trace).walk(output)
    mapping, duplicates = {}, set()
    for field, kind in KINDS.items():
        if isinstance(output.get(field), list):
            _reassign(output[field], kind, mapping, duplicates)

    def remap(refs):
        return [mapping[r] if isinstance(r, str) and r in mapping and r not in duplicates else r for r in refs]

    targets = output.get("diagnostic_targets")
    if isinstance(targets, list):
        for target in targets:
            if isinstance(target, dict) and isinstance(target.get("origin_refs"), list):
                target["origin_refs"] = remap(target["origin_refs"])
        _reassign(targets, "target", mapping, duplicates)
    probe = output.get("probe_recommendation")
    if isinstance(probe, dict):
        for key in ("unresolved_target_ids", "uncertainty_refs"):
            if isinstance(probe.get(key), list):
                probe[key] = remap(probe[key])
    return output


def complete_reply(reply_bytes, input_json):
    """Bytes in, bytes out. A reply that is not valid JSON is returned unchanged (the validator reports it)."""
    try:
        output = a.parse(reply_bytes)
        trace = a.parse(input_json)["trace"]
    except (a.Invalid, ValueError, UnicodeError, RecursionError, KeyError, TypeError):
        return reply_bytes
    return a.serialize(complete(output, trace))
