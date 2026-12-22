"""MESEC through the OpenRouter Batch API (half price, 2026-12-14). Same prompts, checks and output limit as run_long_output.py.

Each job (one case under one condition) runs in its own process. Instead of calling the API, it writes the request to
<queue>/req and waits for <queue>/res. The dispatcher collects waiting requests, sends them as one batch, and hands back the
replies. MESEC steps depend on each other, so a case needs about 9 batches, one after another.

  python -m error_classification.ESEC.multi_turn.run_batch --plan <plan.json> --execute      (paid: needs the user's go)
  ... the same command again after a stop: running jobs and submitted batches are picked up, nothing is sent twice
plan.json: {"approval": {"status": "approved", "approved_by": ..., "budget_usd": 1.8}, "queue": dir,
            "model": "openai/gpt-6-luna", "price_in": 5e-08, "price_out": 2.5e-07, "reasoning_effort": "high",
            "jobs": [{"name": ..., "output": dir, "argv": [flags of run.py]}]}
model / prices / reasoning_effort are optional (defaults below = the 2026-12-14 setting). reasoning_effort is added to
EVERY call of the job (2026-12-16, user: same model and effort as the teammate's B1, gpt-6-luna effort high).
At most MAX_PER_BATCH requests go in one batch.
The budget is checked before every batch (reported cost + running batches + the estimate of the new one).
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

MODEL, ENDPOINT, URL = 'openai/gpt-5.6-luna', '/v1/chat/completions', 'https://openrouter.ai/api/v1/batches'
PRICE_IN, PRICE_OUT = 0.10e-6, 0.60e-6       # batch price per token, checked 2026-12-14
EXPECTED_OUTPUT_TOKENS = 4000                # for the budget estimate only
QUIET_SECONDS, POLL_SECONDS, MAX_TRIES, MAX_PER_BATCH = 15, 30, 3, 400
MAX_JOBS = 200                               # job processes at the same time (~270 MB each); the rest start when one ends
FINAL = {'completed', 'failed', 'expired', 'cancelled'}


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False), encoding='utf-8')
    tmp.replace(path)


class BatchRequestError(RuntimeError):
    def __init__(self, message, status_code=None):
        super().__init__(message)
        self.status_code = status_code


class QueueClient:
    """Stands in for the OpenAI client inside a job: chat.completions.create waits for the batch reply."""
    def __init__(self, queue, name, base_url, wait=2):
        self.queue, self.name, self.base_url, self.wait, self.n = Path(queue), name, base_url, wait, 0
        self.chat = self.completions = self

    def create(self, **body):
        from openai.types.chat import ChatCompletion
        body = {**{k: v for k, v in body.items() if k != 'extra_body'}, **(body.get('extra_body') or {})}
        ident = f'{self.name}-{self.n:03d}'
        self.n += 1
        write(self.queue / 'req' / f'{ident}.json', body)
        path = self.queue / 'res' / f'{ident}.json'
        while not path.exists():
            time.sleep(self.wait)
        reply = json.loads(path.read_text(encoding='utf-8'))
        if reply.get('error'):
            raise BatchRequestError(reply['error'].get('message', 'batch request failed'), reply['error'].get('status'))
        return ChatCompletion.construct(**reply['body'])

    def close(self):
        pass


def job(queue, name, argv, effort=None):
    from error_classification.evidence_staged_method.api.multiturn_runner import MultiturnRunner
    from error_classification.ESEC.multi_turn import run_long_output, run_open_model
    run_open_model.install()
    connect = MultiturnRunner.initialize_api_connection
    if effort:
        build = MultiturnRunner.build_chat_completion_arguments

        def build_effort(self, *args, **kwargs):
            result = build(self, *args, **kwargs)
            result['reasoning_effort'] = effort
            return result

        MultiturnRunner.build_chat_completion_arguments = build_effort

    def connect_queue(self, *args, **kwargs):
        connect(self, *args, **kwargs)
        base = self.client.base_url
        self.client.close()
        self.client = QueueClient(queue, name, base)

    MultiturnRunner.initialize_api_connection = connect_queue
    run_long_output.main(argv)


class Http:
    def __init__(self, key):
        import httpx
        self.client = httpx.Client(timeout=180, headers={'Authorization': 'Bearer ' + key})

    def submit(self, body):
        r = self.client.post(URL, json=body)
        if r.status_code != 202:
            raise BatchRequestError(f'submit HTTP {r.status_code}: {r.text[:600]}', r.status_code)
        return r.json()

    def get(self, ident):
        """The batch, or None when it cannot be read right now."""
        import httpx
        try:
            r = self.client.get(f'{URL}/{ident}')
        except httpx.HTTPError:
            return None
        if r.status_code == 200:
            return r.json()
        if r.status_code == 429 or r.status_code >= 500 or r.status_code == 404:
            return None
        raise BatchRequestError(f'read HTTP {r.status_code}: {r.text[:600]}', r.status_code)


def estimate(body, price_in=PRICE_IN, price_out=PRICE_OUT):
    return sum(len(m['content']) for m in body['messages']) / 3.5 * price_in + EXPECTED_OUTPUT_TOKENS * price_out


class Dispatcher:
    """State lives in <queue>/batches.json, so a restart continues the submitted batches."""
    def __init__(self, queue, http, budget, log=print, model=MODEL, price_in=PRICE_IN, price_out=PRICE_OUT):
        self.queue, self.http, self.budget, self.log = Path(queue), http, budget, log
        self.model, self.price_in, self.price_out = model, price_in, price_out
        self.path = self.queue / 'batches.json'
        self.batches = json.loads(self.path.read_text()) if self.path.exists() else []
        self.tries = {}
        for b in self.batches:
            for i in b['ids']:
                self.tries[i] = self.tries.get(i, 0) + 1

    def save(self):
        write(self.path, self.batches)

    def open(self):
        return [b for b in self.batches if not b.get('done')]

    def spent(self):
        return sum(b.get('cost') or 0 for b in self.batches)

    def waiting(self):
        busy = {i for b in self.open() for i in b['ids']}
        return [p for p in sorted((self.queue / 'req').glob('*.json'))
                if p.stem not in busy and not (self.queue / 'res' / p.name).exists()]

    def submit(self, paths):
        bodies = {p.stem: json.loads(p.read_text(encoding='utf-8')) for p in paths}
        bad = {i for i, b in bodies.items() if b.get('model') not in (None, self.model)}
        if bad:
            raise SystemExit(f'requests with another model than {self.model}: {sorted(bad)[:3]}')
        cost = sum(estimate(b, self.price_in, self.price_out) for b in bodies.values())
        held = self.spent() + sum(b['estimate'] for b in self.open())
        if held + cost > self.budget:
            raise SystemExit(f'budget: ${held:.3f} used or running + ${cost:.3f} new > ${self.budget:.2f}; nothing sent')
        # endpoint/model/provider must come before requests
        got = self.http.submit(dict(endpoint=ENDPOINT, model=self.model, provider=dict(only=['openai']),
                                    requests=[dict(custom_id=i, body=b) for i, b in bodies.items()]))
        self.batches.append(dict(id=got['id'], ids=list(bodies), estimate=cost, sent=time.time()))
        for i in bodies:
            self.tries[i] = self.tries.get(i, 0) + 1
        self.save()
        self.log(time.strftime('%H:%M:%S'), 'sent', got['id'], len(bodies), 'requests, spent so far', round(self.spent(), 4))

    def collect(self, b):
        got = self.http.get(b['id'])
        if not got or got.get('status') not in FINAL or got['status'] == 'completed' and got.get('results') is None:
            return
        b.update(done=True, status=got['status'], cost=(got.get('usage') or {}).get('cost') or 0, seconds=round(time.time() - b['sent']),
                 provider=got.get('provider'), error=got.get('error'))
        write(self.queue / 'raw' / f"{b['id']}.json", got)
        rows = {r['custom_id']: r for r in got.get('results') or []}
        for i in b['ids']:
            response = (rows.get(i) or {}).get('response') or {}
            body = response.get('body') or {}
            if body.get('choices'):
                u = body.setdefault('usage', {})
                if u.get('cost') is None:
                    u.update(cost=(u.get('prompt_tokens') or 0) * self.price_in + (u.get('completion_tokens') or 0) * self.price_out,
                             cost_source='batch token price')
                write(self.queue / 'res' / f'{i}.json', dict(body=body))
            elif self.tries[i] >= MAX_TRIES:
                error = (rows.get(i) or {}).get('error') or body.get('error') or got.get('error') or {}
                write(self.queue / 'res' / f'{i}.json', dict(error=dict(message=str(error.get('message') or got['status'])[:500],
                                                                     status=response.get('status_code'))))
        self.save()
        self.log(time.strftime('%H:%M:%S'), b['status'], b['id'], f"{sum(1 for i in b['ids'] if (self.queue / 'res' / (i + '.json')).exists())}/{len(b['ids'])}",
                 f"{b['seconds']} s ${b['cost']}", b['error'] or '')
        if b['status'] == 'failed':
            raise SystemExit(f"batch {b['id']} failed: {b['error']}. Jobs keep waiting; fix and run the same command again.")


def alive(pid):
    try:
        state = Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()[0]
        return state != 'Z' and b'run_batch' in Path(f'/proc/{pid}/cmdline').read_bytes()
    except OSError:
        return False


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--plan', type=Path, required=True)
    ap.add_argument('--execute', action='store_true')
    ap.add_argument('--job')
    a = ap.parse_args(argv)
    plan = json.loads(a.plan.read_text())
    queue, jobs = Path(plan['queue']).resolve(), plan['jobs']
    if a.job:
        j = next(j for j in jobs if j['name'] == a.job)
        return job(queue, j['name'], [*j['argv'], '--output', j['output'], '--execute'], plan.get('reasoning_effort'))
    if not a.execute:
        return print(f'{len(jobs)} jobs planned; nothing sent')
    approval = plan['approval']
    if approval.get('status') != 'approved' or not approval.get('budget_usd'):
        raise SystemExit('plan is not approved')
    from error_classification.ESEC.multi_turn import run
    cfg = run.load_config().get('run', {})
    run.load_key(cfg)
    d = Dispatcher(queue, Http(os.environ[cfg['api_key_env']]), approval['budget_usd'], lambda *x: print(*x, flush=True),
                   plan.get('model', MODEL), plan.get('price_in', PRICE_IN), plan.get('price_out', PRICE_OUT))
    pids_path = queue / 'jobs.json'
    pids = json.loads(pids_path.read_text()) if pids_path.exists() else {}
    (queue / 'logs').mkdir(parents=True, exist_ok=True)
    pending = [j for j in jobs if j['name'] not in pids]

    def start():
        while pending and sum(1 for p in pids.values() if alive(p)) < MAX_JOBS:
            j = pending.pop(0)
            with open(queue / 'logs' / (j['name'] + '.log'), 'w') as log:
                p = subprocess.Popen([sys.executable, '-B', '-W', 'ignore', '-m', 'error_classification.ESEC.multi_turn.run_batch', '--plan',
                                      str(a.plan), '--job', j['name']], stdout=log, stderr=log, cwd=run.ROOT, start_new_session=True)
            pids[j['name']] = p.pid
            write(pids_path, pids)

    start()
    seen, changed, polled = set(), time.time(), 0
    while True:
        start()
        running = [n for n, p in pids.items() if alive(p)]
        now = {p.stem for p in d.waiting()}
        if now != seen:
            seen, changed = now, time.time()
        busy = {i.rsplit('-', 1)[0] for b in d.open() for i in b['ids']}
        everyone = {i.rsplit('-', 1)[0] for i in now} | busy >= set(running)
        if now and (time.time() - changed > QUIET_SECONDS) and (everyone or time.time() - changed > 120):
            waiting = d.waiting()
            for k in range(0, len(waiting), MAX_PER_BATCH):
                d.submit(waiting[k:k + MAX_PER_BATCH])
            seen = set()
        if time.time() - polled > POLL_SECONDS:
            for b in d.open():
                d.collect(b)
            polled = time.time()
        if not running and not d.open() and not pending:
            break
        time.sleep(3)
    print('DONE, cost', round(d.spent(), 4), 'batches', len(d.batches), flush=True)


if __name__ == '__main__':
    main()
