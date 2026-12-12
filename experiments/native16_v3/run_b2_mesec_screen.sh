#!/usr/bin/env bash
# Launch B2-only Native16 (6 workers, OpenRouter openai/gpt-6-luna, locked MESEC from main)
# Reuses friend's B0 & B1 (Xie questions + MESEC classifications) from main without re-running them.
set -uo pipefail
v3_tools="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
v3_parent="${V3_PARENT:-/home/sp2026rageval2/DFARag/outputs/question_generation/b2_native16_v2_min1_20261212}"
v3_experiment="${V3_EXPERIMENT:-/home/sp2026rageval2/DFARag/outputs/question_generation/native16_b2_mesec_20261212}"
v3_python="${QG_PY:-/disk/sp2026rageval/winny/github_jaist/mtrag_rag/.venv-selfrag/bin/python}"
mesec_model="${MESEC_MODEL:-openai/gpt-6-luna}"

export OPENAI_BASE_URL=https://openrouter.ai/api/v1
if [[ -z "${OPENROUTER_API_KEY:-}" ]]; then
    printf 'OpenRouter credential (OPENROUTER_API_KEY) must be exported before launch.\n' >&2
    exit 1
fi

if [[ ! -d "$v3_experiment" ]]; then
    "$v3_python" -B -u "$v3_tools/prepare.py" \
        --parent "$v3_parent" \
        --output "$v3_experiment" \
        --python "$v3_python" \
        --arms b2 \
        --classifier mesec \
        --mesec-model "$mesec_model" \
        --import-main-baselines || exit 1
fi

"$v3_python" -B -u "$v3_experiment/.engine/run.py" --experiment "$v3_experiment" --run
v3_exit=$?
printf '%s\n' "$v3_exit" > "$v3_experiment/screen_exit_code.txt"
"$v3_python" -B -u "$v3_tools/publish.py" --experiment "$v3_experiment"
printf '%s\n' "$?" > "$v3_experiment/publish_exit_code.txt"
printf 'B2-only MESEC runner exited %s; checkpoints retained.\n' "$v3_exit"
exec bash --noprofile --norc -i
