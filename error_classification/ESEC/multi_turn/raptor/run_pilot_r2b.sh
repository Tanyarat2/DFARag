#!/bin/bash
# r2b: re-run only the 5 first-turn cases that failed in r2 (RecursionError in the mt_v1 resolver, fixed).
# Same mt_v1 config and inputs as r2. Budget = what is left of the r2 approval ($1.1 - $0.707).
set -e
cd "/disk/sp2026rageval/kh/Project/propose method"
source .envrc >/dev/null 2>&1
D=error_classification/ESEC/multi_turn/raptor
.venvs/ragchecker-official/bin/python -B -m error_classification.multiturn_v1.run_mt_v1 \
  --input Failure_data/Raptor.json \
  --case-ids "Raptor:1c74814752c3f9d4ed0b99c16e1ed192#1" "Raptor:4751cd8210b4adb8bce5cbc3fe913096#1" \
             "Raptor:6af5334fbd010b919d7fa174823abd12#1" "Raptor:af5e45e59e1254e0b7869cb477674d02#1" \
             "Raptor:dc1aaac0b33553d8c897d4150955d803#1" \
  --history-evidence $D/history_evidence_raptor.json \
  --execute --spend-budget-usd 0.39 \
  --model openai/gpt-5.6-luna --api-base-url https://openrouter.ai/api/v1 --api-key-env JEV_API_KEY \
  --temperature-policy send --answerability-tasks dataset/mtrag_reference/generation_tasks/reference.jsonl \
  --output result/error_classification/multiturn_raptor_20261207/runs/raptor20_mtv1_luna_r2b_turn1
