#!/bin/bash
# Paid multi-turn pilot r2 on new Raptor data: mt_v1 config (unanswerable_shortcut) + core-need resolver
# + --answerability-tasks. Budget $1.1 (user go for r2, 2026-12-07). No cache reuse: r1 cases differ (answerability proof added), so recovery refuses them.
set -e
cd "/disk/sp2026rageval/kh/Project/propose method"
source .envrc >/dev/null 2>&1
D=error_classification/ESEC/multi_turn/raptor
.venvs/ragchecker-official/bin/python -B -m error_classification.multiturn_v1.run_mt_v1 \
  --input Failure_data/Raptor.json --all-cases \
  --history-evidence $D/history_evidence_raptor.json \
  --execute --spend-budget-usd 1.1 \
  --model openai/gpt-5.6-luna --api-base-url https://openrouter.ai/api/v1 --api-key-env JEV_API_KEY \
  --temperature-policy send --answerability-tasks dataset/mtrag_reference/generation_tasks/reference.jsonl \
  --output result/error_classification/multiturn_raptor_20261207/runs/raptor20_mtv1_luna_r2
