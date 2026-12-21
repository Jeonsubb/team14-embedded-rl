#!/bin/zsh
# 12-20 fold10: 선생(fold8 + 쥔 동안 반지름 방향 보정) 평가 + 기준 재현 확인
M=/tmp/pp_diag/dst16_c.zip
for x in hs45:0.0045 hs30:0.0030 hs60:0.0060; do HOLD_SHIFT_M=${x##*:} zsh /tmp/pp_scripts/ev17.sh ${x%%:*} $M; done
zsh /tmp/pp_scripts/ev17.sh bchk $M
/Users/jeondonghun/embeded/.venv/bin/python /tmp/hs/e17sum.py base bchk hs30 hs45 hs60
echo TEACH_DONE
