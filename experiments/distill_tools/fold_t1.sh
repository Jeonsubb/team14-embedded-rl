#!/bin/zsh
M=/tmp/pp_diag/dst8_0.zip
cd /tmp
S=/tmp/pp_scripts/fold_cfg.sh
STOP_MODE=2 $S ft_a $M 6
STOP_MODE=2 EE_NEAR_BASE_Z_SLOPE=2.0 $S ft_b $M 6
STOP_MODE=2 EE_NEAR_BASE_Z_SLOPE=2.0 JOINT_SYNC=1 $S ft_c $M 6
echo DONE
