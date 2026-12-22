"""Shared zero-shot request and candidate contracts. All provider I/O is external."""
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
import re
from pathlib import Path

from jsonschema import Draft202012Validator, RefResolver
from module_a import analyzer as a

HERE = Path(__file__).parent
PROMPT = (HERE / "generator_v1.txt").read_bytes()
REVISION = "diagnostic-generator-v1"
POLICY = json.loads((HERE / "policies.json").read_bytes())
SCHEMAS = {k: json.loads((HERE / (k + ".schema.json")).read_bytes())
           for k in ("candidates", "review", "observation", "update", "record")}
# Register the sole cross-document reference in memory. No remote schema lookup.
VALIDATORS = {k: Draft202012Validator(v) for k, v in SCHEMAS.items()}
VALIDATORS["record"] = Draft202012Validator(SCHEMAS["record"], resolver=RefResolver(
    base_uri="", referrer=SCHEMAS["record"], store={"candidates.schema.json": SCHEMAS["candidates"]}))
for validator in VALIDATORS.values():
    validator.check_schema(validator.schema)


def fingerprint():
    result = {k: {"version": v["version"], "sha256": a.digest(v)} for k, v in POLICY.items()}
    result["prompt"] = {"version": REVISION, "sha256": sha256(PROMPT).hexdigest()}
    for name in SCHEMAS:
        result[name + "_schema_sha256"] = sha256((HERE / (name + ".schema.json")).read_bytes()).hexdigest()
    result["implementation_sha256"] = {
        name: sha256((HERE / name).read_bytes()).hexdigest()
        for name in ("contracts.py", "validation.py", "dynamic.py")
    }
    return result


def checked(name, raw):
    try:
        obj = a.parse(raw)
        a.check_schema(VALIDATORS[name], obj, name)
        return obj
    except a.Invalid:
        raise
    except (ValueError, RecursionError, OverflowError):
        raise a.Invalid("invalid_json") from None


@dataclass(frozen=True)
class Settings:
    model: str = "offline-synthetic"
    temperature: float = 0
    seed: int | None = None
    max_output_tokens: int = 2048
    backend_determinism: str = "unknown"

    def wire(self):
        a.require(isinstance(self.model, str) and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._:/-]{0,127}", self.model) and
                  type(self.temperature) in (float, int) and 0 <= self.temperature <= 2 and
                  (self.seed is None or type(self.seed) is int) and
                  type(self.max_output_tokens) is int and self.max_output_tokens > 0 and
                  self.backend_determinism in ("unknown", "documented", "not_guaranteed"), "invalid_settings")
        wire = asdict(self)
        del wire["backend_determinism"]
        if self.seed is None:
            del wire["seed"]
        return wire


@dataclass(frozen=True, init=False)
class Original:
    snapshot: a.SnapshotBinding
    trace: bytes
    analysis: bytes

    def __init__(self, input_json, result_json, snapshot, analysis_receipt, limit=131072):
        trace = a.mock_trace_payload(input_json, snapshot=snapshot, max_input_bytes=limit)
        # Independently held release receipt commits to the result bytes AND full parent.
        a.require(analysis_receipt == a.digest([asdict(snapshot), sha256(result_json).hexdigest()]),
                  "analysis_binding_mismatch")
        result = a.parse(result_json)
        a.check_schema(a.RESULT, result, "module_a")
        a.require(result["status"] == "validated_mock", "unavailable_analysis")
        findings = result["analysis"]
        occurrences = a.validate_output(findings, a.parse(trace))
        a.require(occurrences == result["lexical_occurrences"], "analysis_occurrence_mismatch")
        object.__setattr__(self, "snapshot", snapshot)
        object.__setattr__(self, "trace", trace)
        object.__setattr__(self, "analysis", a.serialize(findings))

    def state(self):
        findings = a.parse(self.analysis)
        return {"corpus_coverage": "unresolved", "hypotheses": {h["family"]: h["state"] for h in findings["hypotheses"]},
                "original_targets": [t["id"] for t in findings["diagnostic_targets"]],
                "potentially_addressed": [], "unknowns": [u["id"] for u in findings["unknowns"]]}


def active(state):
    return {k for k, v in state["hypotheses"].items() if v in ("open", "unresolved")}


def sources(trace, history):
    """Map occurrence handles to exact source text; repeated passage IDs remain distinct."""
    result = {}

    def add(handle, text, **identity):
        result[handle] = {"text": text, **identity}

    def stages(t, prefix="", obs=None):
        for stage, order, key in (("R0", "rank", "text"), ("C0", "ordinal", "effective_text")):
            for item in t[stage] or []:
                identity = {k: v for k, v in item.items() if k != key}
                add(prefix + stage + "/" + str(item[order]), item[key], stage=stage,
                    observation_id=obs, **identity)
    for key in ("q0", "a0"):
        add(key, trace[key], stage=key, observation_id=None)
    for h in trace["H"] or []:
        add("H/" + h["turn_id"], h["text"], stage="H", turn_id=h["turn_id"], observation_id=None)
    stages(trace)
    for event in history:
        alias = event["observation_id"]
        if event["response"] is not None:
            add(alias + "/response", event["response"], stage="response", observation_id=alias)
        stages(event, alias + "/", alias)
    return result


def _request(original, state, history, settings, limit):
    trace = a.parse(original.trace)
    payload = {"trace": trace, "analysis": a.parse(original.analysis), "state": state,
               "step": len(history)+1, "observations": history, "source_handles": list(sources(trace, history))}
    body = {**settings.wire(), "messages": [{"role": "system", "content": PROMPT.decode()},
                                          {"role": "user", "content": a.serialize(payload).decode()}],
            "response_schema": SCHEMAS["candidates"]}
    raw = a.serialize(body)
    a.require(type(limit) is int and limit > 0, "invalid_limit")
    if len(raw) > limit:
        raise a.OverLimit(len(raw), limit)
    return raw


def initial_request(original, settings=Settings(), limit=131072):
    """Shared initial interface, including the future static parity fixture."""
    return _request(original, original.state(), [], settings, limit)


def context_policy(probe_type, *, synthetic=False):
    a.require(synthetic, "context_policy_unapproved")
    a.require(probe_type in POLICY["context"]["mapping"], "unknown_probe_type")
    return POLICY["context"]["mapping"][probe_type]


def cost_units(question, probe_type, *, synthetic=False):
    a.require(synthetic, "cost_policy_unapproved")
    p = POLICY["cost"]
    tokens = p["fixed_input_tokens"] + (len(question.encode()) + p["bytes_per_token"]-1)//p["bytes_per_token"]
    return (p["retrieval_calls"][probe_type]*p["retrieval_units"] + tokens*p["input_units_per_token"]
            + p["output_tokens"]*p["output_units_per_token"])


def candidate_batch(raw, *, owner, request_sha256, step, synthetic=False):
    """Bind a single strict model response to a controller-owned request and parent."""
    batch = checked("candidates", raw)["candidates"]
    records = {}
    for order, candidate in enumerate(batch, 1):
        anchor = [owner, request_sha256, step, order, candidate]
        cid = a.digest(anchor)[:32]
        records[cid] = {"candidate_id": cid, "draft": candidate, "generation_step": step,
                        "generation_order": order, "parent": owner,
                        "context_policy": context_policy(candidate["probe_type"], synthetic=synthetic),
                        "prompt_revision": REVISION, "request_sha256": request_sha256, "question_sha256": sha256(candidate["question"].encode()).hexdigest(),
                        "prediction_sha256": a.digest([cid, candidate["predictions"]])}
        a.check_schema(VALIDATORS["record"], records[cid], "candidate_record")
    return records
