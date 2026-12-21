#!/bin/zsh
# 12-12 밤: 멈춤 조건을 붙인 놓기 규칙. 공식+실행기 260 (dst8_0 257) 먼저 -> /tmp/pp_diag/rel_try3.txt
O=/tmp/pp_diag/rel_try3.txt; M=/tmp/pp_diag/dst8_0.zip
B="EXPERT=7 EX_E7_REC=0 EX_E7_DS=0 EX_E7_RES=0 EX_E7_REL=1 EX_REL_E=0.007 STOP_MODE=2"
for cfg in "L4:EX_REL_LEAD=0.004" "L3Q15:EX_REL_LEAD=0.003 EX_REL_QD=0.15" "Q15:EX_REL_QD=0.15" "L2:EX_REL_LEAD=0.002"; do
  t=offr_rel_${cfg%%:*}; extra=${cfg#*:}
  env ${=B} ${=extra} OFFICIAL_ENV=1 MAP_PTS=none zsh /tmp/pp_scripts/map_run.sh $t ready $M 260 0 > /dev/null 2>&1
  echo "== $t ($extra) $(python3 /tmp/pp_scripts/map_sum.py /tmp/pp_diag/map_$t.jsonl | sed -n '1p;/실패 유형/p;/정지 /p' | tr '\n' ' ')" >> $O
done
echo "rel_try3 done" >> $O
