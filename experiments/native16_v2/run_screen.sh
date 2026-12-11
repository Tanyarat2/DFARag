#!/usr/bin/env bash
# Launch this once inside screen; the driver owns four whole-turn workers.
set -uo pipefail
v2_tools="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
v2_experiment="${V2_EXPERIMENT:-/home/sp2026rageval2/DFARag/outputs/question_generation/b2_native16_v2_min1_20261212}"
v2_python="${QG_PY:-/disk/sp2026rageval/winny/github_jaist/mtrag_rag/.venv-selfrag/bin/python}"
export OPENAI_BASE_URL=https://openrouter.ai/api/v1
if [[ -z "${OPENROUTER_API_KEY:-}" ]]; then
    printf 'OPENROUTER_API_KEY must be inherited before starting screen.\n' >&2
    exit 1
fi
cd "$v2_experiment/.runtime" || exit 1
"$v2_python" -B -u "$v2_experiment/run_experiment.py" --run
v2_exit=$?
printf '%s\n' "$v2_exit" > "$v2_experiment/screen_exit_code.txt"
# Publish both successful and incomplete outcomes, with their true status.
"$v2_python" -B -u "$v2_tools/publish_results.py" --experiment "$v2_experiment" --push
v2_publish_exit=$?
printf '%s\n' "$v2_publish_exit" > "$v2_experiment/publish_exit_code.txt"
printf 'V2 runner exit=%s; publication exit=%s. Checkpoints retained.\n' "$v2_exit" "$v2_publish_exit"
exec bash --noprofile --norc -i
