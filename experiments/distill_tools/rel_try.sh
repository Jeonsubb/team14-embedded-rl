#!/bin/zsh
# 12-12 저녁: dst8_0 위에 놓기 규칙(E7_REL)만 얹어 격자 s1 (inh_s1 = 532/560과 비교) -> /tmp/pp_diag/rel_try.txt
O=/tmp/pp_diag/rel_try.txt; M=/tmp/pp_diag/dst8_0.zip
B="EXPERT=7 EX_E7_REC=0 EX_E7_DS=0 EX_E7_RES=0 EX_E7_REL=1 STOP_MODE=2"
for cfg in "r7:EX_REL_E=0.007" "r5:EX_REL_E=0.005" "r7z2:EX_REL_E=0.007 EX_REL_Z=0.020"; do
  t=rel_${cfg%%:*}; extra=${cfg#*:}
  env ${=B} ${=extra} zsh /tmp/pp_scripts/map_run.sh $t ready $M 16 70000 > /dev/null 2>&1
  echo "== $t ($extra) $(python3 /tmp/pp_scripts/appr_sum.py /tmp/pp_diag/map_$t.jsonl | head -1)" >> $O
done
echo "rel_try done" >> $O
