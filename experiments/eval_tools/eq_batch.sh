# 사용: zsh eq_batch.sh  -> /tmp/hs/eqt/{old0,new,old3}_sd.txt 와 csv
REPO=/Users/jeondonghun/embeded/team14-embedded-rl; PY=/Users/jeondonghun/embeded/.venv/bin/python
OUT=/tmp/hs/eqt; mkdir -p $OUT/csv; rm -f $OUT/ALL_DONE
OLD=/tmp/hs/kitA_old/jetson_kit_fold9; NEW=$REPO/jetson_kit_fold9
poses=("-1.70 1.50 1.30" "-1.75 1.55 1.45" "-1.60 1.40 1.00")
{
for sd in $(seq 0 79); do p=${poses[$(( sd % 3 + 1 ))]};
  echo "old0 $sd $OLD real 0 0 $p"; echo "new $sd $NEW - - - $p"; echo "old3 $sd $OLD real 0 3 $p"; done
} | xargs -P ${P:-14} -L 1 zsh -c '
  lab=$0; sd=$1; kit=$2; ld=$3; ef=$4; st=$5; a=$6; b=$7; c=$8
  envs=(RIGID=1 YOLO_FAKE=1 ORACLE_HOLD=1 VISION=yolo_hsv RUNNER_DIR=$kit OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1)
  [ "$ld" != "-" ] && envs+=(LOOP_DT=$ld EDGE_FAR_DEG=$ef STALL_S=$st)
  o=/tmp/hs/eqt/${lab}_$sd.txt
  env $envs /Users/jeondonghun/embeded/.venv/bin/python /Users/jeondonghun/embeded/team14-embedded-rl/tools/fake_ros_sim.py $kit $sd $a $b $c 30 > $o 2>&1
  f=$(grep -o "Saved telemetry CSV : .*" $o | sed "s/Saved telemetry CSV : //"); [ -f "$f" ] && cp "$f" /tmp/hs/eqt/csv/${lab}_$sd.csv'
echo done > $OUT/ALL_DONE
