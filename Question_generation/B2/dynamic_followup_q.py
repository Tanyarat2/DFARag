"""Adaptive interview control, validation, checkpointing and model requests."""
import json
import hashlib
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, TypedDict
import re
import time

from .diagnostic_verification import VERIFICATION_PROMPT, verification_input, validate_verification, restore_quote_whitespace
from .inputs import load_cases
from .model_defaults import DEFAULT_MODEL, REASONING_EFFORTS, reasoning_effort_for
from .api_client import client_options
from .interview_prompts import (
    VERIFIED_PLANNING_RULES, PROMPT, PROMPT_TEMPLATE, TRACE_PLANNING_RULES,
    PILOT_PLANNING_RULES, QUESTION_SOURCE_RULES, PILOT_V2_RULES,
    PILOT_V3_RULES, REVIEWER_PROMPT,
)
from .json_io import write_json as _write_json, json_default as _json_default
from .model_response import InvalidModelResponse, completion_text, field as response_field


class DiagnosticTurn(TypedDict):
    category: str
    question: str
    response: str

class DiagnosticQuestions(TypedDict):
    claim_verification_questions: list[str]
    missing_information_questions: list[str]


V3_ISSUE_TYPES = (
    "missing_detail",
    "unsupported_claim",
    "misinterpretation",
    "turn_drift",
    "abstention",
    "temporal_or_numerical",
)


def build_trace_evidence_summary(case_input, targets):
    """Expose only observed retrieval/context data; never references or labels.

    Target assessments are supplied explicitly by the caller. No keyword search
    is treated as proof of semantic presence or absence. Unassessed support is
    unknown. An absent assessment requires scoped review and complete records.
    """
    collections = ("retrieved_candidates", "generation_context")
    trace_status = case_input.get("trace_status", {})
    observed = {field: case_input.get(field) for field in collections}
    summaries = []
    for target in targets:
        result = {"target_id": target["target_id"], "description": target["description"]}
        for field in collections:
            assessment = target.get(field, {})
            status = assessment.get("status", "unknown")
            if status not in {"present", "absent", "unknown"}:
                raise ValueError("Target support must be present, absent, or unknown")
            citations = assessment.get("citations", [])
            for citation in citations:
                chunks = [c for c in observed[field] or []
                          if c.get("chunk_id") == citation.get("chunk_id")]
                if (not isinstance(citation.get("quote"), str) or not citation["quote"]
                        or not any(citation["quote"] in c.get("text", "") for c in chunks)):
                    raise ValueError("Trace target citation must match an observed chunk exactly")
            if status == "present" and not citations:
                raise ValueError("A present target requires an observed supporting citation")
            if status == "absent" and (not str(trace_status.get(field, "")).startswith("complete")
                    or not assessment.get("reviewed_scope")):
                raise ValueError("Absence requires complete scoped records and a documented review")
            result[field] = {"status": status, "citations": citations,
                             "reviewed_scope": assessment.get("reviewed_scope")}
        summaries.append(result)
    return {"targets": summaries, "collections": observed,
            "collection_completeness": {field: trace_status.get(field, "unknown")
                                        for field in collections},
            "historical_provenance": case_input.get("pipeline_metadata", {}).get(
                "trace_provenance", "Historical identity unverified; respect collection provenance.")}

CATEGORIES = (
    "claim_verification_questions",
    "missing_information_questions",
)

MAX_QUESTIONS = 6


REVIEWER_PROMPT += VERIFIED_PLANNING_RULES

def validate_review_output(value, *, require_stop=False):
    if isinstance(value, str):
        value = json.loads(value)
    required = {"accepted", "reason", "factual_target"}
    allowed = [required | {"stop"}] if require_stop else [required, required | {"stop"}]
    if (not isinstance(value, dict)
            or set(value) not in allowed
            or type(value["accepted"]) is not bool
            or ("stop" in value and type(value["stop"]) is not bool)
            or any(not isinstance(value[field], str) or not value[field].strip()
                   for field in ("reason", "factual_target"))):
        raise ValueError("Reviewer must return accepted and optional stop booleans, reason, and factual_target nonempty strings; CLI requires stop.")
    if value["accepted"] and value.get("stop", False):
        raise ValueError("Reviewer cannot accept a question and stop simultaneously.")
    return value


def build_review_input(conversation_history, user_query, rag_answer, previous_follow_ups,
                       category, question, *, original_context=None, context_provenance=None):
    return {
        "original_query": user_query,
        "conversation_history": conversation_history,
        "failed_rag_answer": rag_answer,
        "original_selected_context": original_context,
        "context_provenance": context_provenance,
        "previous_diagnostic_turns": [
            {key: turn[key] for key in ("category", "question", "response", "evidence_verification", "question_source") if key in turn}
            for turn in previous_follow_ups
        ],
        "candidate": {"category": category, "question": question},
    }


def empty_questions() -> DiagnosticQuestions:
    return {
        "claim_verification_questions": [],
        "missing_information_questions": [],
    }

def build_prompt(
    conversation_history: list[dict[str, str]],
    user_query: str,
    rag_answer: str,
    previous_follow_ups: list[DiagnosticTurn],
    *, trace_evidence=None, original_context=None, context_provenance=None,
) -> str:
    prompt_follow_ups = [
        {key: turn[key] for key in ("category", "question", "response", "evidence_verification", "question_source") if key in turn}
        for turn in previous_follow_ups
    ]
    values = {
        "conversation_history": json.dumps(
            conversation_history, ensure_ascii=False
        ),
        "user_query": user_query,
        "rag_answer": rag_answer,
        "original_context": json.dumps(original_context, ensure_ascii=False),
        "context_provenance": json.dumps(context_provenance, ensure_ascii=False),
        "previous_follow_ups": json.dumps(
            prompt_follow_ups, ensure_ascii=False
        ),
    }

    # One-pass replacement prevents inserted input from being
    # interpreted as another template placeholder.
    pattern = (
        r"\{(conversation_history|user_query|rag_answer|"
        r"previous_follow_ups|original_context|context_provenance)\}"
    )

    prompt = re.sub(
        pattern,
        lambda match: values[match.group(1)],
        PROMPT_TEMPLATE,
    )
    if trace_evidence is not None:
        if trace_evidence.get('policy') == 'selected_first_v1':
            prompt += PILOT_PLANNING_RULES
            if trace_evidence.get('record_question_source'):
                prompt += QUESTION_SOURCE_RULES
            version = trace_evidence.get('interview_version')
            if version == 'v2':
                prompt += PILOT_V2_RULES
            elif version == 'v3':
                prompt += PILOT_V3_RULES
            # The answerer only sees the original prompt passages. Open upstream
            # records to the planner after an unresolved or unsupported probe.
            if not any((t.get('rag_trace') or {}).get('abstained')
                       or (t.get('evidence_verification') or {}).get('unresolved')
                       or any(c['status'] != 'supported' for c in
                              (t.get('evidence_verification') or {}).get('claims', []))
                       for t in previous_follow_ups):
                return prompt
        prior_traces = [{"question": t["question"], "response": t["response"],
                         "rag_trace": {key: (t.get("rag_trace") or {}).get(key)
                                       for key in ("retrieved_candidates", "generation_context",
                                                   "trace_status", "pipeline_metadata")}}
                        for t in previous_follow_ups]
        prompt += ("\n\n" + TRACE_PLANNING_RULES + "\n<trace_evidence_summary>\n"
                   + json.dumps(trace_evidence, ensure_ascii=False)
                   + "\n</trace_evidence_summary>\n<previous_probe_raw_traces>\n"
                   + json.dumps(prior_traces, ensure_ascii=False)
                   + "\n</previous_probe_raw_traces>\n")
    return prompt

def validate_output(raw_output: str) -> DiagnosticQuestions:
    result = json.loads(raw_output)

    if not isinstance(result, dict) or set(result) != set(CATEGORIES):
        raise ValueError("Output must contain exactly the two category keys.")

    for category in CATEGORIES:
        questions = result[category]

        if not isinstance(questions, list):
            raise ValueError(f"{category} must be a list.")

        if any(
            not isinstance(question, str) or not question.strip()
            for question in questions
        ):
            raise ValueError("Questions must be nonempty strings.")

    if sum(len(result[category]) for category in CATEGORIES) > 1:
        raise ValueError("Output must contain at most one question.")

    return result


def normalize_question(question: str) -> str:
    return " ".join(question.casefold().split())


def read_linked_draft(raw_output, answers, *, original_question=None, require_plan=False, plan_version='v2'):
    draft = json.loads(raw_output)
    if not isinstance(draft, dict) or 'question_source' not in draft:
        raise ValueError('Include question_source in the draft.')
    source = draft.pop('question_source')
    questions = validate_output(json.dumps(draft))
    if not any(questions.values()) and source is None:
        return questions, None
    if not any(questions.values()) or not isinstance(source, dict):
        raise ValueError('A nonempty draft needs a question_source object.')
    fields = {'reason', 'answer_turn', 'quote'} | ({'diagnostic_plan'} if require_plan else set())
    if set(source) != fields or not isinstance(source['reason'], str) or not source['reason'].strip():
        raise ValueError('Provide reason, answer_turn and quote.')
    if require_plan:
        plan = source['diagnostic_plan']
        plan_fields = {'original_target', 'unresolved', 'expected_new_evidence', 'decision_change'}
        if plan_version == 'v3':
            plan_fields |= {'issue_type', 'competing_hypotheses'}
        if not isinstance(plan, dict) or set(plan) != plan_fields:
            raise ValueError('Provide the full diagnostic_plan.')
        target = plan['original_target']
        if (not isinstance(target, dict) or set(target) != {'kind', 'quote'}
                or target['kind'] not in {'claim', 'requirement'}
                or not isinstance(target['quote'], str) or not target['quote'].strip()):
            raise ValueError('Specify a claim or requirement and its exact original quote.')
        original = answers[0] if target['kind'] == 'claim' else original_question
        if not original or target['quote'] not in original:
            raise ValueError('The diagnostic target must quote its original answer or question.')
        if plan_version == 'v3':
            if plan['issue_type'] not in V3_ISSUE_TYPES:
                raise ValueError(f'issue_type must be one of {V3_ISSUE_TYPES}.')
            hyps = plan['competing_hypotheses']
            if (not isinstance(hyps, list) or len(hyps) < 2
                    or any(not isinstance(h, str) or not h.strip() for h in hyps)):
                raise ValueError('competing_hypotheses must list at least two nonempty factual explanations.')
        text_fields = {'unresolved', 'expected_new_evidence', 'decision_change'}
        if any(not isinstance(plan[field], str) or not plan[field].strip() for field in text_fields):
            raise ValueError('Explain the unresolved issue, new evidence and decision change.')
    index, quote = source['answer_turn'], source['quote']
    if index is not None or quote is not None:
        if (type(index) is not int or not 0 <= index < len(answers)
                or not isinstance(quote, str) or not quote.strip() or quote not in answers[index]):
            raise ValueError('Use an exact excerpt of the specified earlier answer.')
    return questions, source

class DiagnosticDraftExhausted(RuntimeError):
    """Drafting failed; accepted probes remain usable, with an explicit limitation."""


def generate_next_question(
    conversation_history: list[dict[str, str]],
    user_query: str,
    rag_answer: str,
    previous_follow_ups: list[DiagnosticTurn],
    generate_text: Callable[[str], str],
    *,
    review_question=None,
    review_decisions=None,
    on_review_decision=None,
    trace_evidence=None,
    original_context=None,
    context_provenance=None,
    max_questions: int | None = None,
) -> DiagnosticQuestions:
    budget = MAX_QUESTIONS if max_questions is None else max_questions
    if len(previous_follow_ups) >= budget:
        return empty_questions()

    prompt = build_prompt(
        conversation_history,
        user_query,
        rag_answer,
        previous_follow_ups,
        trace_evidence=trace_evidence,
        original_context=original_context,
        context_provenance=context_provenance,
    )

    previous_questions = {
        normalize_question(turn["question"])
        for turn in previous_follow_ups
    }

    # Retry invalid output without consuming a diagnostic question.
    rejected_drafts = [
        {"question": decision.get("question"), "reason": decision.get("reason")}
        for decision in (review_decisions or [])
        if decision.get("accepted") is False and not decision.get("stop")
    ][-3:]
    last_error = "Use the saved reviewer feedback to choose a distinct target." if rejected_drafts else ""
    version = (trace_evidence or {}).get('interview_version')
    nudged_empty_first = False

    for _ in range(3):
        retry_instruction = (
            "\n\n<rejected_drafts>\n"
            + json.dumps(rejected_drafts, ensure_ascii=False)
            + "\n</rejected_drafts>\n"
            + "Do not repeat or paraphrase these rejected drafts. Correct category errors "
            "without discarding useful reviewer guidance. For duplicate-target feedback, "
            "pivot to a distinct material approach or an explicitly allowed bounded "
            "refinement; if none remains, return both lists empty. Return corrected JSON."
            if last_error
            else ""
        )

        raw_output = generate_text(prompt + retry_instruction)

        try:
            source = None
            if (trace_evidence or {}).get('record_question_source'):
                result, source = read_linked_draft(
                    raw_output, [rag_answer, *(t['response'] for t in previous_follow_ups)],
                    original_question=user_query,
                    require_plan=version in {'v2', 'v3'},
                    plan_version=version if version in {'v2', 'v3'} else 'v2')
            else:
                result = validate_output(raw_output)

            if (version == 'v3' and not previous_follow_ups
                    and not any(result.values()) and not nudged_empty_first):
                nudged_empty_first = True
                raise ValueError(
                    "No first follow-up question was proposed. Before stopping with zero probes "
                    "on a failed turn, check for any abstention, omission, unsupported claim, "
                    "misinterpretation, or multi-turn drift and propose one discriminative open Q1; "
                    "return empty lists if only original trace inspection can resolve the issue or no material factual probe remains."
                )

            if version == 'v3' and previous_follow_ups and not any(result.values()) and review_question is not None:
                stop_input = build_review_input(
                    conversation_history, user_query, rag_answer, previous_follow_ups,
                    'stop_review', 'Review whether this interview can finish.',
                    original_context=original_context, context_provenance=context_provenance)
                stop_input.update(interview_version='v3', stop_proposal=True)
                decision = validate_review_output(review_question(stop_input), require_stop=True)
                if decision['accepted']:
                    raise ValueError('A stop review must set accepted=false and decide stop explicitly.')
                logged = {'category': 'stop_review', 'question': '', **decision}
                if review_decisions is not None:
                    review_decisions.append(logged)
                if on_review_decision is not None:
                    on_review_decision(logged)
                if not decision['stop']:
                    raise ValueError('Stopping rejected: ' + decision['reason'])
                return result

            for category in CATEGORIES:
                for question in result[category]:
                    repeated = normalize_question(question) in previous_questions
                    if review_question is not None:
                        if repeated:
                            decision = {"accepted": False, "reason": "The candidate repeats an earlier diagnostic question.",
                                        "factual_target": "The same fact sought by the earlier question."}
                        else:
                            try:
                                review_input = build_review_input(conversation_history, user_query, rag_answer,
                                                       previous_follow_ups, category, question,
                                                       original_context=original_context,
                                                       context_provenance=context_provenance)
                                if version in {'v2', 'v3'}:
                                    review_input['diagnostic_plan'] = source['diagnostic_plan']
                                    review_input['interview_version'] = version
                                decision = validate_review_output(review_question(review_input))
                                if decision.get("stop") and not previous_follow_ups:
                                    raise ValueError("Reviewer cannot stop before the first completed diagnostic turn.")
                            except ValueError as error:
                                decision = {"accepted": False, "reason": "The question review was invalid: " + str(error),
                                            "factual_target": question}
                        if source and decision.get('accepted'):
                            decision['question_source'] = source
                        if review_decisions is not None:
                            review_decisions.append({"category": category, "question": question, **decision})
                        if on_review_decision is not None:
                            on_review_decision({"category": category, "question": question, **decision})
                        if decision.get("stop"):
                            return empty_questions()
                        if not decision["accepted"]:
                            raise ValueError("Question review rejected the candidate: " + decision["reason"]
                                             + " Choose a distinct material fact, or return both lists empty if none remains.")
                    elif repeated:
                        raise ValueError("The question repeats an earlier diagnostic question")

            return result

        except ValueError as error:
            last_error = str(error)
            rejected_drafts.append({"raw_output": raw_output, "reason": last_error})

    raise DiagnosticDraftExhausted(
        f"Could not generate valid diagnostic output: {last_error}"
    )

def investigate_failure(
    conversation_history: list[dict[str, str]],
    user_query: str,
    rag_answer: str,
    generate_text: Callable[[str], str],
    ask_rag: Callable[[str], str],
    previous_follow_ups: list[DiagnosticTurn] | None = None,
    *, original_context=None, context_provenance=None, max_questions: int | None = None,
) -> list[DiagnosticTurn]:
    budget = MAX_QUESTIONS if max_questions is None else max_questions
    turns = list(previous_follow_ups or [])

    while len(turns) < budget:
        try:
            result = generate_next_question(
                conversation_history=conversation_history,
                user_query=user_query,
                rag_answer=rag_answer,
                previous_follow_ups=turns,
                generate_text=generate_text,
                original_context=original_context,
                context_provenance=context_provenance,
                max_questions=budget,
            )
        except DiagnosticDraftExhausted:
            break

        selected = next(
            (
                (category, result[category][0])
                for category in CATEGORIES
                if result[category]
            ),
            None,
        )

        if selected is None:
            break

        category, question = selected
        response = ask_rag(question)

        turns.append({
            "category": category,
            "question": question,
            "response": response,
        })

    return turns


def _archive_results(results_path):
    run_id = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    backup_dir = results_path.parent / "backups" / run_id
    backup_dir.mkdir(parents=True, exist_ok=False)
    backup_path = backup_dir / results_path.name
    shutil.copy2(results_path, backup_path)
    print(f"Archived B2 diagnostics to {backup_path}", flush=True)
    return backup_path


def run_dynamic_method(rows, generate_text, ask_rag, output_dir=None, *,
                       fresh=False, generation_model=None, review_question=None,
                       reviewer_model=None, trace_evidence_by_id=None,
                       checkpoint_records=None, verify_answer=None, model_settings=None,
                       max_questions=None):
    """Collect at most max_questions probes per case; resume only compatible checkpoints.

    ask_rag returns response text or a dict containing answer and RAG traces.
    fresh archives the complete existing results file before starting new records.
    """
    budget = MAX_QUESTIONS if max_questions is None else max_questions
    if type(budget) is not int or budget < 1:
        raise ValueError("max_questions must be a positive integer")
    root = Path(__file__).resolve().parents[2]
    output_dir = Path(output_dir) if output_dir else root / "result/question_generation/b2"
    results_path = output_dir / "diagnostic_results.json"
    rows = list(rows)
    if not rows:
        return []
    planner_text = (VERIFICATION_PROMPT if verify_answer is not None else "") + PROMPT_TEMPLATE + (TRACE_PLANNING_RULES if trace_evidence_by_id is not None else "")
    if trace_evidence_by_id and any(t.get('policy') == 'selected_first_v1' for t in trace_evidence_by_id.values()):
        planner_text += PILOT_PLANNING_RULES
        if any(t.get('record_question_source') for t in trace_evidence_by_id.values()):
            planner_text += QUESTION_SOURCE_RULES
        if any(t.get('interview_version') == 'v2' for t in trace_evidence_by_id.values()):
            planner_text += PILOT_V2_RULES
        if any(t.get('interview_version') == 'v3' for t in trace_evidence_by_id.values()):
            planner_text += PILOT_V3_RULES
    prompt_sha256 = hashlib.sha256(planner_text.encode("utf-8")).hexdigest()
    reviewer_sha256 = (hashlib.sha256(REVIEWER_PROMPT.encode("utf-8")).hexdigest()
                       if review_question is not None else None)
    if checkpoint_records is not None:
        if fresh:
            raise ValueError("External checkpoint records cannot be combined with fresh")
        saved_records = checkpoint_records
    elif fresh:
        if results_path.exists():
            _archive_results(results_path)
        saved_records = []
    else:
        try:
            saved_records = json.loads(results_path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            saved_records = []
        except json.JSONDecodeError as error:
            raise ValueError("Saved B2 diagnostics are invalid JSON; use --fresh to archive them before restarting.") from error
    if (not isinstance(saved_records, list)
            or any(not isinstance(item, dict) or "query_id" not in item for item in saved_records)):
        raise ValueError("Saved B2 diagnostics must be a list of case records; use --fresh to archive them before restarting.")
    saved_by_id = {str(item["query_id"]): item for item in saved_records}
    if len(saved_by_id) != len(saved_records):
        raise ValueError("Saved B2 diagnostics contain duplicate case IDs; use --fresh before restarting.")
    # Preflight all selected checkpoints before writing or contacting either model.
    for row in rows:
        case_trace = (trace_evidence_by_id[str(row["query_id"])]
                      if trace_evidence_by_id is not None else None)
        trace_hash = (hashlib.sha256(json.dumps(case_trace, sort_keys=True).encode()).hexdigest()
                      if case_trace is not None else None)
        saved = saved_by_id.get(str(row["query_id"]))
        if saved is None:
            continue
        if saved.get("prompt_sha256") != prompt_sha256:
            raise ValueError(f"Saved B2 case {row['query_id']} has a different or unknown prompt fingerprint; use --fresh to archive and regenerate it.")
        if saved.get("planner_trace_sha256") != trace_hash:
            raise ValueError("Saved planner trace inputs differ; use a separate condition checkpoint")
        if generation_model is not None and saved.get("generation_model") != generation_model:
            raise ValueError(f"Saved B2 case {row['query_id']} has a different or unknown question-generation model; use --fresh to archive and regenerate it.")
        if saved.get('model_settings') != model_settings:
            raise ValueError(f"Saved B2 case {row['query_id']} has different or unknown model request settings; use --fresh or a new output folder.")
        if (saved.get("reviewer_prompt_sha256") != reviewer_sha256
                or saved.get("reviewer_model") != (reviewer_model if review_question is not None else None)):
            raise ValueError(f"Saved B2 case {row['query_id']} has a different or unknown question-review configuration; use --fresh to archive and regenerate it.")
        if review_question is not None and saved.get("pending_question"):
            try:
                pending_review = validate_review_output(saved["pending_question"].get("review"))
            except ValueError as error:
                raise ValueError(f"Saved B2 case {row['query_id']} lacks an accepted pending-question review; use --fresh.") from error
            if not pending_review["accepted"]:
                raise ValueError(f"Saved B2 case {row['query_id']} has a rejected pending question; use --fresh.")
        if (saved.get("question") != row["question"]
                or saved.get("rag_answer") != row["original_rag_answer"]
                or saved.get("conversation_history", []) != row.get("conversation_history", [])
                or saved.get('generation_context') != row.get('generation_context')
                or saved.get('context_provenance') != row.get('context_provenance')):
            raise ValueError(f"Saved B2 case {row['query_id']} has different original inputs; use --fresh to archive and regenerate it.")
    records = []
    all_records = list(saved_records)
    for case_index, row in enumerate(rows, 1):
        print(f"B2 case {case_index}/{len(rows)} ({row['query_id']})", flush=True)
        saved = saved_by_id.get(str(row["query_id"]))
        if saved is not None:
            record = saved
        else:
            record = {
                "query_id": str(row["query_id"]),
                "question": row["question"],
                "rag_answer": row["original_rag_answer"],
                "conversation_history": row.get("conversation_history", []),
                "generation_context": row.get('generation_context'),
                "context_provenance": row.get('context_provenance'),
                "turns": [],
                "status": "in_progress",
                "max_questions": budget,
                "prompt_sha256": prompt_sha256,
                "generation_model": generation_model,
                "model_settings": model_settings,
                "reviewer_prompt_sha256": reviewer_sha256,
                "reviewer_model": reviewer_model if review_question is not None else None,
                "review_decisions": [],
                "planner_trace_sha256": (hashlib.sha256(json.dumps(
                    trace_evidence_by_id[str(row["query_id"])], sort_keys=True).encode()).hexdigest()
                    if trace_evidence_by_id is not None else None),
            }
            all_records.append(record)
            saved_by_id[record["query_id"]] = record
        records.append(record)
        _write_json(results_path, all_records)
        try:
            # A saved probe must be verified before planning or resuming completion.
            def verify_pending_turns():
                if verify_answer is None:return
                for turn in record['turns']:
                    if 'evidence_verification' not in turn:
                        payload=verification_input(record['question'],turn)
                        turn['evidence_verification']=validate_verification(verify_answer(payload),payload)
                        _write_json(results_path,all_records)
            verify_pending_turns()
            if record.get("status") == "complete" and not record.get("diagnostics_partial"):
                print(f"  Reusing {len(record['turns'])} recorded probes with the matching prompt.", flush=True)
                continue
            if record.get("diagnostics_partial"):
                record.setdefault("partial_attempts", []).append({
                    "termination_reason": record.get("termination_reason"),
                    "diagnostic_error": record.get("diagnostic_error"),
                    "answered_probes": len(record["turns"]),
                })
                for key in ("diagnostics_partial", "termination_reason", "diagnostic_error"):
                    record.pop(key, None)
                record["status"] = "in_progress"
                _write_json(results_path, all_records)

            def save_review_decision(decision):
                _write_json(results_path, all_records)
                verdict = "stopped" if decision.get("stop") else "accepted" if decision["accepted"] else "rejected"
                print(f"  Question review {verdict}: {decision['reason']}", flush=True)

            while len(record["turns"]) < budget:
                verify_pending_turns()
                pending = record.get("pending_question")
                if pending:
                    category, question = pending["category"], pending["question"]
                else:
                    try:
                        result = generate_next_question(
                            record["conversation_history"], record["question"],
                            record["rag_answer"], record["turns"], generate_text,
                            review_question=review_question,
                            review_decisions=record.setdefault("review_decisions", []) if review_question is not None else None,
                            on_review_decision=save_review_decision if review_question is not None else None,
                            original_context=record.get('generation_context'),
                            context_provenance=record.get('context_provenance'),
                            trace_evidence=(trace_evidence_by_id[str(row["query_id"])]
                                            if trace_evidence_by_id is not None else None),
                            max_questions=budget,
                        )
                    except DiagnosticDraftExhausted as error:
                        record["termination_reason"] = "draft_retries_exhausted"
                        record["diagnostic_error"] = str(error)
                        record["diagnostics_partial"] = True
                        print(f"  Warning: Case {record['query_id']} exhausted drafting retries; "
                              f"proceeding with {len(record['turns'])} accepted probes. {error}",
                              flush=True)
                        break
                    selected = next(((key, result[key][0]) for key in CATEGORIES if result[key]), None)
                    if selected is None:
                        decisions = record.get("review_decisions", [])
                        if decisions and decisions[-1].get("stop"):
                            record["stop_reason"] = decisions[-1]["reason"]
                        print(f"  No distinct question returned; stopping after {len(record['turns'])} probes.", flush=True)
                        break
                    category, question = selected
                    # Save the question before contacting RAG, retaining failed probes.
                    record["pending_question"] = {"category": category, "question": question}
                    if review_question is not None:
                        decision = record["review_decisions"][-1]
                        if 'question_source' in decision:
                            record["pending_question"]["question_source"] = decision["question_source"]
                        record["pending_question"]["review"] = {
                            key: decision[key] for key in ("accepted", "stop", "reason", "factual_target")
                            if key in decision
                        }
                    _write_json(results_path, all_records)
                print(f"  Question {len(record['turns']) + 1}/{budget} ({category}): {question}", flush=True)
                probe = ask_rag(question)
                response = probe.get("answer") if isinstance(probe, dict) else probe
                if not isinstance(response, str) or not response.strip():
                    raise ValueError("RAG adapter must return nonempty response text")
                turn = {"category": category, "question": question, "response": response}
                if 'question_source' in record["pending_question"]:
                    turn['question_source'] = record["pending_question"]["question_source"]
                if review_question is not None:
                    turn["question_review"] = record["pending_question"]["review"]
                if isinstance(probe, dict):
                    turn["rag_trace"] = probe
                record["turns"].append(turn)
                del record["pending_question"]
                _write_json(results_path, all_records)
                verify_pending_turns()
                print(f"  Response: {response}", flush=True)
            if len(record["turns"]) >= budget:
                record["termination_reason"] = "question_budget_exhausted"
            record["status"] = "complete"
            print(f"  Complete: {len(record['turns'])} probes.", flush=True)
        finally:
            _write_json(results_path, all_records)
    return records


QUESTION_MAX_COMPLETION_TOKENS = 2000
REVIEW_MAX_COMPLETION_TOKENS = 4000


class DiagnosticModelRunner:
    """Shared CLI/pilot callbacks with response usage tracked per role."""

    def __init__(self, client, question_model, reviewer_model, *, reasoning_effort=None):
        self.client = client
        self.question_model = question_model
        self.reviewer_model = reviewer_model
        self.reasoning_effort = reasoning_effort
        self.model_settings = {
            role: {'model': model, 'reasoning_effort': reasoning_effort_for(model, reasoning_effort),
                   'max_completion_tokens': limit}
            for role, model, limit in (
                ('question_generation', question_model, QUESTION_MAX_COMPLETION_TOKENS),
                ('question_review', reviewer_model, REVIEW_MAX_COMPLETION_TOKENS),
                ('answer_verification', reviewer_model, 6000))}
        self.on_usage = None
        self.usage = {role: {"api_calls": 0, "api_errors": 0, "prompt_tokens": 0,
                             "completion_tokens": 0, "total_tokens": 0,
                             "response_models": []}
                      for role in ("question_generation", "question_review", "answer_verification")}

    def _request(self, role, model, prompt, token_limit):
        request = dict(model=model, messages=[{"role": "user", "content": prompt}],
                       response_format={"type": "json_object"}, max_completion_tokens=token_limit)
        effort = reasoning_effort_for(model, self.reasoning_effort)
        if effort is not None:
            request['reasoning_effort'] = effort
        usage = self.usage[role]

        def report_usage():
            if self.on_usage is not None:
                self.on_usage(self.usage)

        # SDK retries cover HTTP/network errors. Only retry malformed successful
        # envelopes here, at most twice; authentication/quota errors fail promptly.
        for attempt in range(3):
            try:
                response = self.client.chat.completions.create(**request)
            except Exception:
                usage['api_errors'] += 1
                report_usage()
                raise
            usage['api_calls'] += 1
            tokens = response_field(response, 'usage')
            for name in ('prompt_tokens', 'completion_tokens', 'total_tokens'):
                count = response_field(tokens, name, 0)
                if type(count) is int and count >= 0:
                    usage[name] += count
            actual_model = response_field(response, 'model')
            if isinstance(actual_model, str) and actual_model not in usage['response_models']:
                usage['response_models'].append(actual_model)
            try:
                text = completion_text(response, role=role, model=model)
            except InvalidModelResponse as exc:
                usage['api_errors'] += 1
                report_usage()
                if not exc.retryable or attempt == 2:
                    raise
                time.sleep(0.5 * (attempt + 1))
                continue
            report_usage()
            return text

    def generate_text(self, prompt):
        return self._request("question_generation", self.question_model, prompt, QUESTION_MAX_COMPLETION_TOKENS)

    def review_question(self, payload):
        protocol = ''
        version = payload.get('interview_version')
        if payload.get('stop_proposal'):
            protocol = (
                '\nThis is an interview stopping review. Return accepted=false. '
                'Compare original claims and user requirements with each prior diagnostic_plan '
                'and verified response. Set stop=true only when remaining uncertainty requires '
                'trace inspection or no distinct useful factual question remains. '
                'A supported follow-up alone does not settle other original claims. '
                'If a material untested claim can still be clarified from selected passages, '
                'set stop=false and name the exact anchor, remaining distinction and useful '
                'question direction in reason. Explain resolved and remaining facets in reason. '
                'Do not invent defects or require use of the entire budget.\n' + PILOT_V3_RULES)
        elif version == 'v2':
            protocol = (
                '\nReview the diagnostic_plan against all preceding replies and their verification. '
                'Reject repeated unavailable targets, invented omissions, and unsupported claims '
                'of new information. Require a concrete factual distinction.\n' + PILOT_V2_RULES)
        elif version == 'v3':
            protocol = (
                '\nReview the diagnostic_plan against all preceding replies and their verification. '
                'Require an open, non-leading question that separates the listed competing_hypotheses '
                'for one concrete facet. Reject forced-choice questions that leak expected answers, '
                'repeated unavailable targets, a 3rd+ probe repeating the same unsupported list pattern '
                'when another defect facet (such as scope/turn alignment or timeline/sequence) remains '
                'untested, and trace-only questions that should stop for original-log inspection. '
                'Do NOT set stop=true if an untested temporal/sequence claim or scope/intent shift '
                'in the original answer can still be clarified within budget.\n' + PILOT_V3_RULES)
        raw = self._request("question_review", self.reviewer_model,
                            REVIEWER_PROMPT + protocol + "\n\nINPUT DATA:\n"
                            + json.dumps(payload, ensure_ascii=False), REVIEW_MAX_COMPLETION_TOKENS)
        return validate_review_output(raw, require_stop=True)

    def verify_answer(self, payload):
        feedback=''
        for attempt in range(3):
            raw=self._request('answer_verification',self.reviewer_model,
                VERIFICATION_PROMPT+'\nINPUT DATA:\n'+json.dumps(payload,ensure_ascii=False)+feedback,6000)
            try:
                value, repairs = restore_quote_whitespace(json.loads(raw), payload)
                verified = validate_verification(value, payload)
                if repairs:
                    self.usage['answer_verification'].setdefault('quote_repairs', []).extend(repairs)
                    if self.on_usage is not None:
                        self.on_usage(self.usage)
                return verified
            except (ValueError,TypeError,KeyError) as error:
                feedback=('\nREJECTED OUTPUT (correct its quotes, do not paraphrase):\n'+raw+'\nYour previous output was rejected: '+str(error)+
                    '\nCopy quotes character-for-character from the indicated chunk text. '
                    'Do not normalize punctuation, join separated spans or use ellipses. '
                    'Use multiple evidence entries for separate spans. Return the corrected full JSON.')
                if attempt==2:raise


def main():
    import argparse
    import importlib
    import os

    parser = argparse.ArgumentParser(description="Generate B2 questions and collect actual RAG responses")
    parser.add_argument("--input", type=Path, help="Failure_data JSON, annotation JSONL, or prepared B2 JSON")
    parser.add_argument("--output-dir", type=Path, help="Directory for generated questions and probe traces")
    parser.add_argument("--limit", type=int, default=1)
    parser.add_argument("--model", default=os.environ.get("DYNAMIC_QUESTION_MODEL", DEFAULT_MODEL))
    parser.add_argument("--fresh", action="store_true",
                        help="Archive existing diagnostics and regenerate the selected cases with the current prompt")
    parser.add_argument("--review-model", default=os.environ.get("DYNAMIC_REVIEW_MODEL", DEFAULT_MODEL),
                        help="Question reviewer model; defaults to DYNAMIC_REVIEW_MODEL or " + DEFAULT_MODEL)
    parser.add_argument('--reasoning-effort', choices=REASONING_EFFORTS,
                        default=os.environ.get('DYNAMIC_REASONING_EFFORT'),
                        help='Luna defaults to low; other models use provider defaults unless set')
    parser.add_argument("--rag-adapter", default="Question_generation.B2.dragonball_rag_adapter:ask_rag",
                        help="Importable module:function accepting a question and returning RAG response text")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    dataset_path = args.input or root / "dataset/singleturn/single_turn_dragonball.json"
    rows = load_cases(dataset_path, args.limit)
    try:
        options = client_options()
    except ValueError as exc:
        parser.error(str(exc))
    module, function = args.rag_adapter.split(":", 1)
    adapter = importlib.import_module(module)
    ask_rag = getattr(adapter, function)
    if module in {"Question_generation.B2.dragonball_rag_adapter",
                  "failure_classification.rag.dragonball_rag_adapter"}:
        adapter.check_runtime()

    try:
        from openai import OpenAI
    except ImportError as exc:
        raise RuntimeError("The dynamic question generator requires the OpenAI Python package. Install it in this environment with: python -m pip install openai") from exc
    client = OpenAI(**options)

    runner = DiagnosticModelRunner(client, args.model, args.review_model,
                                   reasoning_effort=args.reasoning_effort)
    run_dynamic_method(rows, runner.generate_text, ask_rag, output_dir=args.output_dir, fresh=args.fresh, generation_model=args.model,
                       review_question=runner.review_question, reviewer_model=args.review_model,
                       model_settings=runner.model_settings)


if __name__ == "__main__":
    main()
