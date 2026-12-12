#!/bin/bash
# Paid B0 multi-turn pilot on new Raptor data. Approved by the user 2026-12-07, budget $2.
set -e
cd "/disk/sp2026rageval/kh/Project/propose method"
source .envrc >/dev/null 2>&1
D=error_classification/ESEC/multi_turn/raptor
.venvs/ragchecker-official/bin/python -B -m error_classification.evidence_staged_method.run_multiturn \
  --input Failure_data/Raptor.json --all-cases \
  --history-evidence $D/history_evidence_raptor.json \
  --execute --spend-budget-usd 2 \
  --model openai/gpt-5.6-luna --api-base-url https://openrouter.ai/api/v1 --api-key-env JEV_API_KEY \
  --temperature-policy send \
  --output result/error_classification/multiturn_raptor_20261207/runs/raptor20_b0_luna_r1
