"""MESEC with a higher output limit for Luna (2026-12-12). Same as run.py (same prompts, checks, options) except: every
call may write up to 16,000 tokens (timeout 600 s). Why: Luna's staged_answer_sources reply was cut at 7,000 tokens on
long Raptor answers, so the claim checks were lost. Compare B0 / B1 / B2 only when all of them use this same limit.
  python -m error_classification.ESEC.multi_turn.run_long_output [the flags of run.py]
"""
import json
import sys

from error_classification.ESEC.multi_turn import run, run_open_model


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    run_open_model.install()
    out = run.output_dir(argv)
    new = out is not None and not out.exists()
    try:
        run.main(argv)
    finally:
        if new and out.exists():
            (out / 'long_output_settings.json').write_text(json.dumps(dict(
                min_output_tokens=run_open_model.MIN_OUTPUT_TOKENS, timeout_seconds=run_open_model.TIMEOUT_SECONDS), indent=2))


if __name__ == '__main__':
    main()
