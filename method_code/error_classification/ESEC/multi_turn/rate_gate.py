"""Shared requests-per-minute gate for all processes on this machine (2026-12-17). A new OpenRouter account may send only
20 requests per minute to openai/gpt-6-luna; MESEC B0/B1, MESEC B2 and B2 QG all use the same key, so every process
waits here before a request. The gate only delays requests; prompts and replies are unchanged.

  RATE_GATE_FILE=<path> RATE_GATE_RPM=18   (no RATE_GATE_FILE: no gate)
"""
import fcntl
import json
import os
import time


def wait():
    path = os.environ.get('RATE_GATE_FILE')
    if not path:
        return
    limit = int(os.environ.get('RATE_GATE_RPM', '18'))
    while True:
        with open(path, 'a+') as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            f.seek(0)
            try:
                stamps = [t for t in json.loads(f.read() or "[]") if isinstance(t, (int, float))]
            except ValueError:
                stamps = []
            now = time.time()
            stamps = [t for t in stamps if now - t < 60]
            if len(stamps) < limit:
                stamps.append(now)
                f.seek(0)
                f.truncate()
                f.write(json.dumps(stamps))
                return
            pause = 60 - (now - min(stamps)) + 0.5
        time.sleep(max(0.5, pause))


def install_mesec():
    """Wait before every MESEC request (the engine builds the request arguments right before sending)."""
    from error_classification.evidence_staged_method.api.multiturn_runner import MultiturnRunner
    if getattr(MultiturnRunner, '_rate_gate', False):
        return
    build = MultiturnRunner.build_chat_completion_arguments

    def build_gated(self, *args, **kwargs):
        result = build(self, *args, **kwargs)
        wait()
        return result

    MultiturnRunner.build_chat_completion_arguments = build_gated
    MultiturnRunner._rate_gate = True
