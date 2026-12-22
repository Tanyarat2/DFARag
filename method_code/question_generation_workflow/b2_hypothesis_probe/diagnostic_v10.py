"""mtrag_gen_v10 (2026-12-13, user): v8 + the main question is also asked when the user's message is ambiguous.
v8 writes a question for the most likely reading but does not send it (11 of the 110 used turns). v10 sends it, says in
the finding that it is only ONE reading, and keeps the readings check. Every prompt is the v8 one, so a turn whose need is
clear runs exactly as in v8. insufficient_context turns are still not asked (no known referent).
Designed on the 110 used turns (ask_ambiguous/RESULT.md): development, not a test. No gold field or label is read here.
"""
import json
import re

_CLARIFY = re.compile(r'^\W*(?:are|were|do|did)\s+you\s+(?:asking|referring|talking|mean|want)\b', re.I)
NOTE = (' The user\'s message can be read in more than one way. This follow-up asked only ONE reading, chosen by the '
        'diagnostic step; the user may have meant another one. That the original answer follows a different reading '
        'does not by itself show a failure.')


def asks_back(question):
    """A question that asks what the user meant: the RAG cannot answer it."""
    return bool(_CLARIFY.search(question or ''))


class ReplayLLM:
    """Reuses a saved reply when the request of this case is identical to a saved one; any other call is made live.
    So a v10 turn differs from its saved v8 turn only where the extra question changes the input."""
    def __init__(self, live, saved):
        self.live, self.saved, self.reused, self.log = live, saved, 0, None
        self.case = None

    @staticmethod
    def key(stage, system, user, schema):
        return json.dumps([stage, system, user, schema], sort_keys=True, ensure_ascii=False)

    @classmethod
    def load(cls, live, folders):
        """folders: {case_id: saved case folder with calls.jsonl}"""
        saved = {}
        for case, folder in folders.items():
            for line in (folder / 'calls.jsonl').read_text(encoding='utf-8').split('\n'):
                if line.strip():
                    c = json.loads(line)
                    m, rf = c['request']['messages'], c['request']['response_format']
                    if c['finish'] == 'stop':
                        saved.setdefault((case, cls.key(c['stage'], m[0]['content'], m[1]['content'],
                                                        rf['json_schema']['schema'])), c)
        return cls(live, saved)

    def __call__(self, stage, system, user, schema):
        hit = self.saved.get((self.case, self.key(stage, system, user, schema)))
        if hit:
            self.reused += 1
            self.log(dict(hit, reused=True, usage={}))
            return json.loads(hit['reply'])
        self.live.log = self.log
        return self.live(stage, system, user, schema)
