"""MESEC with a higher output limit for Luna (2026-12-12). Same as run.py (same prompts, checks, options) except: every
call may write up to 16,000 tokens (timeout 600 s). Why: Luna's staged_answer_sources reply was cut at 7,000 tokens on
long Raptor answers, so the claim checks were lost. Compare B0 / B1 / B2 only when all of them use this same limit.
  python -m error_classification.ESEC.multi_turn.run_long_output [the flags of run.py] [--reasoning-effort high]
--reasoning-effort (2026-12-17, opt-in): add reasoning_effort to every call (normal calls; same field run_batch adds).
"""
import json
import sys

from error_classification.ESEC.multi_turn import rate_gate, run, run_open_model


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    effort = None
    if '--reasoning-effort' in argv:
        at = argv.index('--reasoning-effort')
        effort = argv[at + 1]
        del argv[at:at + 2]
    if '--estimate-missing-cost' in argv:      # 2026-12-17: see run_open_model.estimate_missing_cost
        at = argv.index('--estimate-missing-cost')
        run_open_model.estimate_missing_cost(*(float(x) for x in argv[at + 1].split(',')))
        del argv[at:at + 2]
    run_open_model.install()
    rate_gate.install_mesec()          # no-op unless RATE_GATE_FILE is set
    if effort:
        from error_classification.evidence_staged_method.api.multiturn_runner import MultiturnRunner
        build = MultiturnRunner.build_chat_completion_arguments

        def build_effort(self, *args, **kwargs):
            result = build(self, *args, **kwargs)
            result['reasoning_effort'] = effort
            return result

        MultiturnRunner.build_chat_completion_arguments = build_effort
    out = run.output_dir(argv)
    new = out is not None and not out.exists()
    try:
        run.main(argv)
    finally:
        if new and out.exists():
            (out / 'long_output_settings.json').write_text(json.dumps(dict(
                min_output_tokens=run_open_model.MIN_OUTPUT_TOKENS, reasoning_effort=effort, timeout_seconds=run_open_model.TIMEOUT_SECONDS), indent=2))


if __name__ == '__main__':
    main()
