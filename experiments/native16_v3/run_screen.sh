#!/usr/bin/env bash
set -uo pipefail
v3_tools="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
v3_experiment="${V3_EXPERIMENT:-/home/sp2026rageval2/DFARag/outputs/question_generation/native16_v3_fair_20261212}"
v3_python="${QG_PY:-/disk/sp2026rageval/winny/github_jaist/mtrag_rag/.venv-selfrag/bin/python}"
export OPENAI_BASE_URL=https://openrouter.ai/api/v1
if [[ -z "${OPENROUTER_API_KEY:-}" ]]; then
    printf 'OpenRouter credential must be inherited before launch.\n' >&2
    exit 1
fi
"$v3_python" -B -u "$v3_experiment/.engine/run.py" --experiment "$v3_experiment" --run
v3_exit=$?
printf '%s\n' "$v3_exit" > "$v3_experiment/screen_exit_code.txt"
"$v3_python" -B -u "$v3_tools/publish.py" --experiment "$v3_experiment" --push
printf '%s\n' "$?" > "$v3_experiment/publish_exit_code.txt"
printf 'V3 runner exited %s; checkpoints retained.\n' "$v3_exit"
exec bash --noprofile --norc -i
