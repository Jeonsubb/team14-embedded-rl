# 사용: OUT=... zsh hext2.sh label:kitdir:vision [...]  (seed 70~149 새 시드, 하네스, 실행기 놓기 보정 끔)
REPO=/Users/jeondonghun/embeded/team14-embedded-rl; PY=/Users/jeondonghun/embeded/.venv/bin/python
OUT=${OUT:-/tmp/rl_ana/hext2}; mkdir -p $OUT; rm -f $OUT/ALL_DONE
poses=("-1.70 1.50 1.30" "-1.75 1.55 1.45" "-1.60 1.40 1.00")
{
for sd in $(seq 70 149); do p=${poses[$(( sd % 3 + 1 ))]}; for lk in "$@"; do L=${lk%%:*}; R=${lk#*:}; K=${R%%:*}; V=${R##*:}; echo "sd_${sd}_$L $K - $sd $p $V"; done; done
} | xargs -P ${P:-16} -L 1 zsh -c 'pl=$2; [ "$pl" = "-" ] && pl=""; OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 RIGID=1 YOLO_FAKE=1 ORACLE_HOLD=1 HOLD_SHIFT_MM=0 VISION=$7 CUBE_PLACE=$pl RUNNER_DIR=$1 '$PY' '$REPO'/tools/fake_ros_sim.py $1 $3 $4 $5 $6 30 > '$OUT'/$0.txt 2>&1'
echo done > $OUT/ALL_DONE
