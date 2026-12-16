"""Drop the oldest conversation turns from a prompt, ONLY after the provider refused it for being too long (user, 2026-12-14).

Rule: with the incorrect answer at turn n, the oldest (n - 1) // 2 earlier turns may be dropped: turn 3 -> turn 1,
turn 5 -> turns 1 and 2, turns 1 and 2 -> nothing. A turn that the resolver cited to understand the question is kept.
Their text is replaced by a short note; turn numbers, ids and record structure stay. The refused call is sent once more.
If nothing can be dropped, or it is still too long, the error is raised as before. Prompts that fit are never touched.
Active in run_open_model.py and run_long_output.py; each use is written to <output>/history_trim.jsonl.
"""
import json
import re

from error_classification.evidence_staged_method.api.multiturn_runner import ConfigurationError, MultiturnRunner
from error_classification.evidence_staged_method.evidence.document_text_pool import json_segments

POLICY = 'mesec_history_trim_on_overflow_v1'
TOO_LONG = re.compile(r'maximum context length|context_length_exceeded|context length is|prompt is too long', re.I)
RECORD = re.compile(r'history_(?:user|assistant)_(\d+)')
TEXT_KEYS = ('text', 'quote', 'content')


def max_dropped(n):
    return max(0, (n - 1) // 2)


def dropped_turns(n, protected=()):
    return [t for t in range(1, max_dropped(n) + 1) if t not in set(protected)]


def cited_turns(resolution):
    """Turns the resolver needed (evidence, constraints, corrections). Message 2(t-1) is the user's, 2t-1 the answer."""
    items = [e for k in ('evidence', 'constraints', 'corrections') for e in (resolution or {}).get(k) or []]
    return {e['message_index'] // 2 + 1 for e in items if type(e.get('message_index')) is int}


def trim(prompt, turns, history):
    """Prompt without the text of these turns. Only conversation records inside the prompt's JSON are changed."""
    turns = set(turns)
    note = lambda t: f'[turn {t} omitted: prompt too long]'
    message_turn = {}
    for i, m in enumerate(history):
        message_turn.setdefault((m['role'], m['content']), set()).add(i // 2 + 1)

    def turn_of(d):
        for key in ('message_index', 'history_message_index'):
            if type(d.get(key)) is int:
                return d[key] // 2 + 1
        for key in ('id', 'ref', 'record_ref', 'item_id'):
            found = RECORD.search(str(d.get(key) or ''))
            if found:
                return int(found[1]) // 2 + 1
        same = message_turn.get((d.get('role'), d.get('content')))       # plain {role, content} messages
        return min(same) if same and same <= turns else None

    def walk(v):
        if isinstance(v, list):
            return [walk(x) for x in v]
        if not isinstance(v, dict):
            return v
        t = turn_of(v)
        return {k: note(t) if t in turns and k in TEXT_KEYS and isinstance(x, str) else walk(x) for k, x in v.items()}

    out, at = [], 0
    for start, end, value in json_segments(prompt):
        new = walk(value)
        out += [prompt[at:start], prompt[start:end] if new == value else json.dumps(new, ensure_ascii=False)]
        at = end
    return ''.join(out) + prompt[at:]


def remember(runner, case):
    runner.trim_case = dict(case_id=case.get('case_id'), n=int(case['pipeline_metadata']['target_turn']),
                            history=case.get('conversation_history') or [], cited=None)


def remembering(resolve):
    """Wrap the resolver so the runner knows which earlier turns the question refers to."""
    def wrapper(runner, case, *args, **kwargs):
        record, audit = resolve(runner, case, *args, **kwargs)
        info = getattr(runner, 'trim_case', None)
        if isinstance(info, dict):
            info['cited'] = sorted(cited_turns(record))
        return record, audit
    return wrapper


def install():
    if getattr(MultiturnRunner, '_history_trim', False):
        return
    ask = MultiturnRunner.ask_json

    def ask_json(self, **request):
        guard = getattr(self, 'spending_guard', None)
        unknown = guard.unknown_cost_responses if guard else 0
        try:
            return ask(self, **dict(request))
        except ConfigurationError as error:
            info = getattr(self, 'trim_case', None)
            if not TOO_LONG.search(str(error)) or not info:
                raise
            # Before the resolver has answered nothing is known to be needed, so only the plain rule applies.
            turns = dropped_turns(info['n'], info['cited'] or ())
            shorter = trim(request['prompt'], turns, info['history']) if turns else request['prompt']
            if len(shorter) >= len(request['prompt']):
                raise
            if guard:
                guard.unknown_cost_responses = unknown      # a refused request is not billed
            if self.checkpoint_path is not None:
                with (self.checkpoint_path.parent.parent / 'history_trim.jsonl').open('a', encoding='utf-8') as f:
                    f.write(json.dumps(dict(policy=POLICY, case_id=info['case_id'], stage=request['stage'], target_turn=info['n'],
                                            dropped_turns=turns, kept_because_cited=info['cited'],
                                            chars_before=len(request['prompt']), chars_after=len(shorter))) + '\n')
            return ask(self, **dict(request, prompt=shorter))

    MultiturnRunner.ask_json = ask_json
    MultiturnRunner._history_trim = True
