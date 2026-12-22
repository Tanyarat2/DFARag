#!/bin/bash
# Build B2 packets from both QG run folders into one folder (cases already there are kept; free).
cd "$(dirname "$0")/../.."   # project root
R=question_generation_workflow/b2_hypothesis_probe/runs/dragonball235_b2h_v2_r1
P=question_generation_workflow/b2_hypothesis_probe/b2_packages/dragonball235_b2h_v2_r1
T=$(mktemp -d); mkdir -p $P
for r in $R ${R}_part2 ${R}_part3; do
  [ -d $r ] || continue
  /usr/bin/python3.12 -B question_generation_workflow/b2_hypothesis_probe/build_dragonball_packets.py --run $r --output $T/$(basename $r) || exit 1
  for f in $T/$(basename $r)/[0-9]*.json; do cp -n $f $P/ 2>/dev/null; done
  cp $T/$(basename $r)/summary.json $P/summary_$(basename $r).json
done
ls $P/[0-9]*.json | wc -l
