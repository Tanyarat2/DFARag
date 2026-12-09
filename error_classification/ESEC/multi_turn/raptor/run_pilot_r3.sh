#!/bin/bash
# PREPARED 2026-12-08, NOT RUN. Paid multi-turn pilot r3 on Raptor with full MESEC (settings error_classification/conf/MESEC.yaml):
# core-need resolver + E12 extended + subject fix + multi-turn E5/E6 + prof E8 (no E8 when E7 explains it). Query rewrite HIDDEN (hide_rewritten_query, 2026-12-08).
# Needs the user's explicit go (and an approval entry in approval.json) before running. Estimated ~$0.9 (r2 cost $0.86).
set -e
cd "/disk/sp2026rageval/kh/Project/propose method"
# Inputs, model, budget, output: the "run" section of error_classification/conf/MESEC.yaml.
.venvs/ragchecker-official/bin/python -B -m error_classification.ESEC.multi_turn.run --execute
