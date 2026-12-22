#!/bin/bash
# Dragon Ball B2-H QG on all 235 cases (user go 2026-12-18). Resume: rerun with the cases not done as a new _partN folder.
cd "$(dirname "$0")/../.."   # project root
source .envrc >/dev/null 2>&1
export RATE_GATE_FILE="$PWD/result/error_classification_other/condition_comparison/dragonball235_b2h_r1/rate_gate.json" RATE_GATE_RPM=18
OUT=question_generation_workflow/b2_hypothesis_probe/runs/dragonball235_b2h_v2_r1${PART:-}
.venvs/ragchecker-official/bin/python -B question_generation_workflow/b2_hypothesis_probe/run_hypothesis_probe.py --mode execute --all-cases --workers ${WORKERS:-1} \
  --budget-usd ${BUDGET:-4.0} ${CASES:+--cases $CASES} --output $OUT 2>&1 | tee $OUT.log
