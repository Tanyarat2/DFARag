"""MESEC with an open-weight model (2026-12-12). Same as run.py (same prompts, checks and options) plus two run-time
settings that only open models get:
  - output limit of every call at least MIN_OUTPUT_TOKENS: Qwen spends ~5,800 hidden reasoning tokens, so the engine's
    7,000 limit cut its answers (staged_answer_sources, all 4 trial cases);
  - API timeout TIMEOUT_SECONDS instead of 120 s, because longer answers take longer.
No engine file is edited, and Luna / OpenAI models are refused here, so saved Luna results and settings stay as they are.
  python -m error_classification.ESEC.multi_turn.run_open_model --model qwen/... [the flags of run.py] [--no-reasoning]
                                                                    [--long-provider siliconflow]
--provider: every call to that OpenRouter provider only (2026-12-17). With --long-provider too: short prompts -> --provider, long -> --long-provider.
--long-provider: prompts over LONG_PROMPT_CHARS go to that OpenRouter provider only (DeepInfra takes 40,960 tokens in all).
"""
import json
import sys

from error_classification.ESEC.multi_turn import history_trim, run
from error_classification.evidence_staged_method.api.multiturn_runner import MultiturnRunner

MIN_OUTPUT_TOKENS = 16000
TIMEOUT_SECONDS = 600
LONG_PROMPT_CHARS = 60000


def install():
    history_trim.install()
    if getattr(MultiturnRunner, '_open_model', False):
        return
    build, connect = MultiturnRunner.build_chat_completion_arguments, MultiturnRunner.initialize_api_connection

    def build_open(self, *args, **kwargs):
        result = build(self, *args, **kwargs)
        for key in ('max_completion_tokens', 'max_tokens'):
            if key in result:
                result[key] = max(result[key], MIN_OUTPUT_TOKENS)
        return result

    def connect_open(self, *args, **kwargs):
        connect(self, *args, **kwargs)
        # max_retries 8 (2026-12-17): the SDK waits and resends on HTTP 429 (new account: 20 requests/min for gpt-6-luna)
        self.client = self.client.with_options(timeout=TIMEOUT_SECONDS, max_retries=8)

    MultiturnRunner.build_chat_completion_arguments = build_open
    MultiturnRunner.initialize_api_connection = connect_open
    MultiturnRunner._open_model = True


def switch_reasoning_off():
    """--no-reasoning: every call asks OpenRouter for no hidden reasoning. Called by main() only, never by run_long_output (Luna)."""
    build = MultiturnRunner.build_chat_completion_arguments

    def build_plain(self, *args, **kwargs):
        result = build(self, *args, **kwargs)
        result['extra_body'] = dict(result.get('extra_body') or {}, reasoning=dict(enabled=False))
        return result

    MultiturnRunner.build_chat_completion_arguments = build_plain


def send_long_prompts_to(provider, min_chars=None):
    build = MultiturnRunner.build_chat_completion_arguments
    min_chars = LONG_PROMPT_CHARS if min_chars is None else min_chars

    def build_routed(self, *args, **kwargs):
        result = build(self, *args, **kwargs)
        if sum(len(str(m.get('content') or '')) for m in result['messages']) > min_chars:
            result['extra_body'] = dict(result.get('extra_body') or {}, provider=dict(order=[provider], allow_fallbacks=False))
        return result

    MultiturnRunner.build_chat_completion_arguments = build_routed


def estimate_missing_cost(price_in, price_out):
    """--estimate-missing-cost IN,OUT (2026-12-17, qwen only): a response without a reported USD cost gets an estimate
    from its token counts at these per-token prices (set above the real price) instead of stopping the turn. Counted in
    usage as estimated_cost=True; the guard and the budget still apply."""
    from error_classification.evidence_staged_method.api import spending
    observe = spending.SpendingGuard.observe

    def observe_estimated(self, response_id, usage):
        if not isinstance(usage, dict) or usage.get('cost') is None:
            print('MISSING_COST', response_id, json.dumps(usage, default=str)[:600], file=sys.stderr, flush=True)
        if isinstance(usage, dict) and usage.get('cost') is None and usage.get('prompt_tokens') is not None:
            usage = dict(usage, cost=usage['prompt_tokens'] * price_in + (usage.get('completion_tokens') or 0) * price_out,
                         estimated_cost=True)
            self.estimated_cost_responses = getattr(self, 'estimated_cost_responses', 0) + 1
        return observe(self, response_id, usage)

    spending.SpendingGuard.observe = observe_estimated


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    model = argv[argv.index('--model') + 1] if '--model' in argv else ''
    if '/' not in model or model.startswith('openai/'):
        raise SystemExit('run_open_model needs --model <open-weight OpenRouter id>; use run.py for Luna')
    no_reasoning = '--no-reasoning' in argv
    argv = [x for x in argv if x != '--no-reasoning']
    long_provider, all_provider = None, None
    if '--long-provider' in argv:
        at = argv.index('--long-provider')
        long_provider = argv[at + 1]
        del argv[at:at + 2]
    if '--estimate-missing-cost' in argv:
        at = argv.index('--estimate-missing-cost')
        estimate_missing_cost(*(float(x) for x in argv[at + 1].split(',')))
        del argv[at:at + 2]
    if '--provider' in argv:        # 2026-12-17: EVERY call to this provider (some providers omit the cost -> SpendingError)
        at = argv.index('--provider')
        all_provider = argv[at + 1]
        del argv[at:at + 2]
    install()
    if no_reasoning:
        switch_reasoning_off()
    if all_provider and long_provider:
        # 2026-12-22 (user: qwen on deepinfra): short prompts -> all_provider only, long ones -> long_provider only
        send_long_prompts_to(all_provider, min_chars=-1)
        send_long_prompts_to(long_provider)
    elif all_provider:
        send_long_prompts_to(all_provider, min_chars=-1)
    elif long_provider:
        send_long_prompts_to(long_provider)
    out = run.output_dir(argv)
    new = out is not None and not out.exists()
    try:
        run.main(argv)
    finally:
        if new and out.exists():
            (out / 'open_model_settings.json').write_text(json.dumps(dict(
                model=model, reasoning='off' if no_reasoning else 'model default', min_output_tokens=MIN_OUTPUT_TOKENS, long_prompt_provider=long_provider, all_calls_provider=all_provider, long_prompt_chars=LONG_PROMPT_CHARS, timeout_seconds=TIMEOUT_SECONDS), indent=2))


if __name__ == '__main__':
    main()
