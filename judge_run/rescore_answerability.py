"""Attach matching mtRAG answerability and rescore saved judgments without API calls.

Writes a separate run, leaving the source dataset and original judgments intact.
All task IDs, questions, answers, contexts and reference answers must match.
"""

import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
import re

from judge_mtrag import NO_ANSWER_ANSWERABILITY, harmonic, idk_conditioned


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()]


def rescore(source, prepared, results, reference):
    """Validate everything before producing new inputs, results and audit records."""
    tasks = {}
    for task in reference:
        task_id = task["task_id"]
        if task_id in tasks:
            raise ValueError("Duplicate reference task: " + task_id)
        tasks[task_id] = task
    rows = copy.deepcopy(source)
    by_turn = {}
    for row in rows:
        key = (row["conversation_id"], row["turn"])
        if key in by_turn:
            raise ValueError("Duplicate source turn: %s" % (key,))
        by_turn[key] = row
    inputs = copy.deepcopy(prepared)
    outputs = copy.deepcopy(results)
    by_id = {record["id"]: record for record in inputs}
    if len(by_id) != len(inputs) or len({r["id"] for r in outputs}) != len(outputs):
        raise ValueError("Duplicate conversation ID")
    if set(by_id) != {r["id"] for r in outputs}:
        raise ValueError("Results must contain every prepared conversation exactly once")
    changes, seen = [], set()
    for result in outputs:
        record = by_id[result["id"]]
        original_input = {k: v for k, v in record.items() if k != "id"}
        if result["input"] != original_input:
            raise ValueError("Saved judgment input differs: " + result["id"])
        if result["judge"].get("turn_rule") == "stop_at_first_failure":
            raise ValueError("All turns must have saved judgments")
        evaluations = result["evaluation"]["turn_evaluations"]
        n = len(record["ground_truth_answers"])
        if [t["turn"] for t in evaluations] != list(range(1, n + 1)):
            raise ValueError("Missing or unordered judged turns")
        if len(record["conversation"]) != n * 2 or len(record["contexts"]) != n:
            raise ValueError("Invalid prepared input lengths")
        labels = []
        for i, turn in enumerate(evaluations):
            key = (result["id"], i + 1)
            row = by_turn[key]
            seen.add(key)
            task = tasks[row["task_id"]]
            question = row.get("question", row.get("raw_user_query"))
            reference_questions = [m["text"] for m in task["input"] if m["speaker"] == "user"]
            if (not reference_questions or reference_questions[-1].strip() != question.strip()
                    or record["conversation"][2 * i] != {"role": "user", "content": question}
                    or record["conversation"][2 * i + 1] != {"role": "assistant", "content": row["answer"]}):
                raise ValueError("Question/answer mismatch: " + row["task_id"])
            if record["ground_truth_answers"][i] != task["targets"][0]["text"]:
                raise ValueError("Reference answer mismatch: " + row["task_id"])
            passages = row.get("selected_passages", row.get("retrieved_passages"))
            if passages is None or record["contexts"][i] != [p["text"] for p in passages]:
                raise ValueError("Saved selected context mismatch: " + row["task_id"])
            answerability = task.get("Answerability", task.get("answerability"))
            if (not isinstance(answerability, list) or len(answerability) != 1
                    or answerability[0] not in {"ANSWERABLE", "PARTIAL", "UNANSWERABLE", "CONVERSATIONAL"}):
                raise ValueError("Missing/unsupported reference answerability: " + row["task_id"])
            label = answerability[0]
            for previous in (row.get("answerability"),
                             [record["answerability"][i]] if record.get("answerability") and record["answerability"][i] else None):
                if previous is not None and previous != answerability:
                    raise ValueError("Conflicting existing answerability: " + row["task_id"])
            scores = turn["scores"]
            if turn["label"] not in {"correct", "incorrect"} or scores["idk"] not in (0, 0.5, 1):
                raise ValueError("Incomplete saved judgment")
            parts = [scores["RB_llm_norm"]]
            if scores["RL_F"] is not None:
                parts.append(scores["RL_F"])
            if not math.isclose(harmonic(parts), scores["phi"], rel_tol=1e-12, abs_tol=1e-12):
                raise ValueError("Saved phi does not match original scoring definition")
            before = {"answerability": scores["answerability"], "score": scores["conditioned_score"], "label": turn["label"]}
            score = idk_conditioned(label, scores["idk"], scores["phi"])
            threshold = result["judge"]["thresholds"]["mtrag"]
            turn["label"] = "correct" if score >= threshold else "incorrect"
            scores["answerability"], scores["conditioned_score"] = label, score
            idk_ok = scores["idk"] == 1 if label in NO_ANSWER_ANSWERABILITY else scores["idk"] != 1
            scores["metric_verdicts"]["IDK"] = "correct" if idk_ok else "incorrect"
            scores["metric_verdicts"]["conditioned"] = turn["label"]
            turn["reasoning"] = re.sub(
                r"answerability=\S+ -> conditioned score [0-9.]+",
                "answerability=%s -> conditioned score %.3f" % (label, score), turn["reasoning"], count=1)
            labels.append(label)
            row["answerability"] = answerability
            changes.append({"conversation_id": key[0], "turn": key[1], "task_id": row["task_id"],
                            "before": before, "after": {"answerability": label, "score": score, "label": turn["label"]}})
        record["answerability"] = labels
        result["input"]["answerability"] = labels
        first = next((t["turn"] for t in evaluations if t["label"] == "incorrect"), None)
        result["evaluation"]["first_failed_turn"] = first
        result["evaluation"]["conversation_label"] = "incorrect" if first is not None else "correct"
    if seen != set(by_turn):
        raise ValueError("Source contains turns missing from the prepared inputs")
    return rows, inputs, outputs, changes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "input", "results", "reference", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    fingerprints = {name: {"path": str(getattr(args, name).resolve()),
                           "sha256": hashlib.sha256(getattr(args, name).read_bytes()).hexdigest()}
                    for name in ("source", "input", "results", "reference")}
    rows, inputs, outputs, changes = rescore(read_jsonl(args.source), read_json(args.input),
                                           read_json(args.results), read_jsonl(args.reference))
    for result in outputs:
        result["judge"]["answerability_rescore"] = {"method": "existing idk_conditioned; no model calls",
                                                    "manifest": "answerability_rescore.json"}
    manifest = {"sources": fingerprints, "model_calls": 0, "conversations": len(inputs), "turns": len(rows),
                "score_changes": sum(c["before"]["score"] != c["after"]["score"] for c in changes),
                "label_changes": sum(c["before"]["label"] != c["after"]["label"] for c in changes),
                "correct": sum(c["after"]["label"] == "correct" for c in changes), "turn_changes": changes}
    upstream = args.reference.with_name("reference_source.json")
    if upstream.is_file():
        provenance = json.loads(upstream.read_text(encoding="utf-8-sig"))
        if provenance["sha256"] != fingerprints["reference"]["sha256"]:
            raise ValueError("Upstream reference fingerprint does not match the downloaded file")
        manifest["reference_upstream"] = provenance
    args.out.mkdir(parents=True, exist_ok=False)
    for name, data in (("input.json", inputs), ("out.mtrag.json", outputs), ("answerability_rescore.json", manifest)):
        (args.out / name).write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (args.out / "source.answerability.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    print(json.dumps({k: v for k, v in manifest.items()
                      if k not in {"sources", "turn_changes", "reference_upstream"}}))


if __name__ == "__main__":
    main()
