#!/bin/zsh
# 12-12 밤: 놓기 규칙(E7_REL) 확인 - 격자 s2(80000)와 접힌 자세 격자. 비교: dst8_0 그대로 (map_sm2_dst8_0_s2 1072 묶음의 s2, map_inh_fold 521)
O=/tmp/pp_diag/rel_try.txt; M=/tmp/pp_diag/dst8_0.zip
B="EXPERT=7 EX_E7_REC=0 EX_E7_DS=0 EX_E7_RES=0 EX_E7_REL=1 STOP_MODE=2"
for e in 0.007 0.005; do
  t=rel_s2_$e; env ${=B} EX_REL_E=$e zsh /tmp/pp_scripts/map_run.sh $t ready $M 16 80000 > /dev/null 2>&1
  echo "== $t $(python3 /tmp/pp_scripts/appr_sum.py /tmp/pp_diag/map_$t.jsonl | head -1)" >> $O
  t=rel_fold_$e; env ${=B} EX_REL_E=$e EE_NEAR_BASE_Z_SLOPE=2.0 zsh /tmp/pp_scripts/map_run.sh $t fold $M 16 70000 > /dev/null 2>&1
  echo "== $t $(python3 /tmp/pp_scripts/appr_sum.py /tmp/pp_diag/map_$t.jsonl | head -1)" >> $O
done
echo "rel_try2 done" >> $O
