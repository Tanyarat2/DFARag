"""Separate, atomic annotation files for the three human reviewers."""

import datetime
import json
import os
import pathlib
import re
import tempfile
import threading

from failure_taxonomy import EXTRA_TYPES, LEGACY_TYPES, TAXONOMY, TAXONOMY_VERSION

from run_catalog import ANNOTATORS
RUN_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}\Z")
FIELDS = {"conversation_number", "human_label", "human_score_band", "failure_type", "failure_types", "legacy_failure_types", "failure_taxonomy", "notes", "review_complete", "flagged_for_review",
          "gold_assessment", "gold_notes", "evidence"}
CHOICES = {
    "human_label": {"", "correct", "incorrect", "uncertain"},
    "human_score_band": {"", "low", "mid", "high"},
    "failure_type": {"", *TAXONOMY, *EXTRA_TYPES, *LEGACY_TYPES},
    "failure_taxonomy": {TAXONOMY_VERSION},
    "gold_assessment": {"", "supported", "questionable", "incorrect"},
}


def validate_changes(changes, valid_keys):
    if not isinstance(changes, dict):
        raise ValueError("changes must be an object keyed by turn.")
    for key, entry in changes.items():
        if key not in valid_keys:
            raise ValueError("An annotation turn does not belong to this run.")
        if not isinstance(entry, dict) or set(entry) - FIELDS:
            raise ValueError("Annotation fields are invalid.")
        for field, value in entry.items():
            if field == 'conversation_number':
                if not isinstance(value, str) or not re.fullmatch(r'C[0-9]{2,}', value):
                    raise ValueError('conversation_number must be a C-number such as C01.')
            elif field in {"review_complete", "flagged_for_review"}:
                if not isinstance(value, bool):
                    raise ValueError(field + " must be true or false.")
            elif field in {"failure_types", "legacy_failure_types"}:
                allowed = set(LEGACY_TYPES) if field == "legacy_failure_types" else CHOICES["failure_type"] - {""}
                if (not isinstance(value, list) or
                        any(not isinstance(item, str) or item not in allowed for item in value) or
                        len(set(value)) != len(value)):
                    raise ValueError(field + " must be a list of distinct valid failure choices.")
                if field == "legacy_failure_types":
                    continue
                if len(value) > 1 and set(value) & set(EXTRA_TYPES):
                    raise ValueError("Alternative outcomes must be selected on their own.")
                legacy = value[0] if len(value) == 1 else ""
                if "failure_type" in entry and entry["failure_type"] != legacy:
                    raise ValueError("failure_type must match the single selection, or be empty for multiple choices.")
            elif field == "evidence":
                if not isinstance(value, list) or any(
                    not isinstance(item, dict) or set(item) != {"source", "locator", "quote"} or
                    any(not isinstance(item[name], str) for name in ("source", "locator", "quote"))
                    for item in value
                ):
                    raise ValueError("Evidence needs source, locator, and quote strings.")
            elif not isinstance(value, str) or field in CHOICES and value not in CHOICES[field]:
                raise ValueError("Invalid annotation value for " + field + ".")


def annotation_records(payload, run, annotator):
    """Read exported arrays and schema-1 live saves without changing their files."""
    if isinstance(payload, list):
        records = payload
    elif (isinstance(payload, dict) and payload.get('schema') == 1
          and isinstance(payload.get('annotations'), dict)):
        if payload.get('run') != run or payload.get('annotator') != annotator:
            raise ValueError('Annotation snapshot run or annotator does not match its destination.')
        records = []
        for key, value in payload['annotations'].items():
            if not isinstance(key, str) or '#' not in key or not isinstance(value, dict):
                raise ValueError('Annotation snapshot entries need a conversation ID, turn and record.')
            cid, turn_text = key.rsplit('#', 1)
            if not cid or not turn_text.isdecimal() or int(turn_text) < 1:
                raise ValueError('Invalid annotation snapshot conversation ID or turn.')
            turn = int(turn_text)
            if value.get('id', cid) != cid or value.get('turn', turn) != turn:
                raise ValueError('Annotation snapshot identity differs from its key.')
            records.append(dict(value, id=cid, turn=turn, annotator=value.get('annotator', annotator)))
    else:
        raise ValueError('Expected an annotation JSON array or a schema-1 live-save object.')
    for record in records:
        if (not isinstance(record, dict) or not isinstance(record.get('id'), str)
                or not record['id'] or type(record.get('turn')) is not int or record['turn'] < 1):
            raise ValueError('Annotation records need a conversation ID and positive integer turn.')
        if record.get('annotator', annotator) != annotator:
            raise ValueError('Annotation record belongs to another annotator.')
    return records


class AnnotationStore:
    def __init__(self, runs_dir):
        self.runs_dir = pathlib.Path(runs_dir).resolve()
        self.lock = threading.RLock()

    def path(self, run, annotator):
        if not RUN_NAME.fullmatch(run) or annotator not in ANNOTATORS:
            raise ValueError("Choose a valid run and annotator (PS, KH, or WN).")
        work_dir = (self.runs_dir / run).resolve()
        if not work_dir.is_relative_to(self.runs_dir) or not work_dir.is_dir():
            raise FileNotFoundError("Run not found.")
        target = (work_dir / "annotations" / (annotator + ".json")).resolve()
        if not target.is_relative_to(work_dir):
            raise ValueError("Annotation path must stay within the run folder.")
        return target

    def read(self, run, annotator):
        with self.lock:
            path = self.path(run, annotator)
            if not path.exists():
                return {"schema": 1, "run": run, "annotator": annotator, "annotations": {}}
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except (ValueError, OSError) as exc:
                raise RuntimeError("Saved annotations could not be read; the file was left unchanged.") from exc
            if (not isinstance(data, dict) or data.get("run") != run or
                    data.get("annotator") != annotator or not isinstance(data.get("annotations"), dict)):
                raise RuntimeError("Saved annotation ownership is invalid; the file was left unchanged.")
            return data

    def patch(self, run, annotator, changes, valid_keys, conversation_numbers=None):
        validate_changes(changes, valid_keys)
        if conversation_numbers is not None:
            changes = {key: dict(entry, conversation_number=conversation_numbers[key])
                       for key, entry in changes.items()}
        with self.lock:
            data = self.read(run, annotator)
            if not changes:
                return data
            data["annotations"].update(changes)
            data["updated_at"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
            target = self.path(run, annotator)
            target.parent.mkdir(exist_ok=True)
            temporary = None
            try:
                with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=target.parent,
                                                 prefix=annotator + ".", suffix=".tmp", delete=False) as stream:
                    temporary = pathlib.Path(stream.name)
                    json.dump(data, stream, ensure_ascii=False, indent=2, allow_nan=False)
                    stream.write("\n")
                os.replace(temporary, target)
            finally:
                if temporary is not None and temporary.exists():
                    temporary.unlink()
            return data
