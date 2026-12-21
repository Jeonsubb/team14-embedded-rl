#!/bin/zsh
# 12-12 밤: 멈춤 조건 놓기 규칙을 격자 s1·s2·접힌에서 (dst8_0: 532, 540, 521 / 조건 없는 r7: 539, 546, 533) -> /tmp/pp_diag/rel_try3.txt
O=/tmp/pp_diag/rel_try3.txt; M=/tmp/pp_diag/dst8_0.zip
B="EXPERT=7 EX_E7_REC=0 EX_E7_DS=0 EX_E7_RES=0 EX_E7_REL=1 EX_REL_E=0.007 STOP_MODE=2"
for cfg in "L2:EX_REL_LEAD=0.002" "Q15:EX_REL_QD=0.15"; do
  n=${cfg%%:*}; extra=${cfg#*:}
  env ${=B} ${=extra} zsh /tmp/pp_scripts/map_run.sh rel4_${n}_s1 ready $M 16 70000 > /dev/null 2>&1
  echo "== rel4_${n}_s1 $(python3 /tmp/pp_scripts/appr_sum.py /tmp/pp_diag/map_rel4_${n}_s1.jsonl | head -1 | cut -d: -f2-)" >> $O
done
for cfg in "L2:EX_REL_LEAD=0.002" "Q15:EX_REL_QD=0.15"; do
  n=${cfg%%:*}; extra=${cfg#*:}
  env ${=B} ${=extra} zsh /tmp/pp_scripts/map_run.sh rel4_${n}_s2 ready $M 16 80000 > /dev/null 2>&1
  echo "== rel4_${n}_s2 $(python3 /tmp/pp_scripts/appr_sum.py /tmp/pp_diag/map_rel4_${n}_s2.jsonl | head -1 | cut -d: -f2-)" >> $O
  env ${=B} ${=extra} EE_NEAR_BASE_Z_SLOPE=2.0 zsh /tmp/pp_scripts/map_run.sh rel4_${n}_fold fold $M 16 70000 > /dev/null 2>&1
  echo "== rel4_${n}_fold $(python3 /tmp/pp_scripts/appr_sum.py /tmp/pp_diag/map_rel4_${n}_fold.jsonl | head -1 | cut -d: -f2-)" >> $O
done
echo "rel_try4 done" >> $O
