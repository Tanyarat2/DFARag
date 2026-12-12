#!/usr/bin/env bash
# Start inside screen; keep a shell open after completion/error for inspection.
set -euo pipefail

qg_repository="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$qg_repository"
QG_PY="${QG_PY:-/disk/sp2026rageval/winny/github_jaist/mtrag_rag/.venv-selfrag/bin/python}"

keep_screen_open() {
    local qg_exit_code=$?
    printf '\nQuestion-generation runner exited with status %s. Checkpoints are saved.\n' "$qg_exit_code"
    printf 'A shell remains open in this screen. Detach with Ctrl+A then D.\n'
    exec bash --noprofile --norc -i
}
trap keep_screen_open EXIT

if [[ -z "${OPENROUTER_API_KEY:-}" && -z "${OPENAI_API_KEY:-}" ]]; then
    # A newly detached screen can inherit VMIN=0; getpass needs blocking input.
    stty sane < /dev/tty
    stty min 1 time 0 < /dev/tty
    OPENROUTER_API_KEY="$("$QG_PY" -c 'import getpass; print(getpass.getpass("OpenRouter API key: ", echo_char="*"))')"
    if [[ -z "$OPENROUTER_API_KEY" ]]; then
        printf '\nNo API key entered; the runner was not started.\n' >&2
        exit 1
    fi
    export OPENROUTER_API_KEY
fi
export OPENAI_BASE_URL=https://openrouter.ai/api/v1

"$QG_PY" -B -m Question_generation.B2.live_pilot \
    --output-dir result/question_generation/native16_live_pilot_6 \
    --workers 4 --max-questions 6 \
    --model openai/gpt-6-luna --reasoning-effort low \
    --retry-until-complete --retry-delay 30
