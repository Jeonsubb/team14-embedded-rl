# 사용: OUT=... LABEL=... KIT=... [VISION=yolo] zsh hall.sh  (배치 16 + seed 0~69 = 86회)
REPO=/Users/jeondonghun/embeded/team14-embedded-rl; PY=/Users/jeondonghun/embeded/.venv/bin/python
mkdir -p $OUT; rm -f $OUT/ALL_DONE
poses=("-1.70 1.50 1.30" "-1.75 1.55 1.45" "-1.60 1.40 1.00")
{
i=0
for pl in 0.300,-0.050,0 0.305,-0.055,0.5 0.310,-0.060,0 0.315,-0.050,0.785 0.300,-0.060,0.785 0.310,-0.052,-0.5 0.285,-0.055,0.3 0.295,-0.045,0 0.285,0.055,0 0.300,0.050,0.785 0.290,-0.058,0.785 0.305,-0.045,-0.3 0.300,0.000,0.785 0.320,0.040,-0.785 0.280,-0.040,-0.785 0.330,0.055,0.785; do
  echo "pl_${i}_$LABEL $KIT $pl 0 ${poses[$(( i % 3 + 1 ))]}"; i=$((i+1)); done
for sd in $(seq 0 69); do echo "sd_${sd}_$LABEL $KIT - $sd ${poses[$(( sd % 3 + 1 ))]}"; done
} | xargs -P ${P:-8} -L 1 zsh -c 'pl=$2; [ "$pl" = "-" ] && pl=""; OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 RIGID=1 YOLO_FAKE=1 ORACLE_HOLD=1 CUBE_PLACE=$pl RUNNER_DIR=$1 '$PY' '$REPO'/tools/fake_ros_sim.py $1 $3 $4 $5 $6 30 > '$OUT'/$0.txt 2>&1'
echo done > $OUT/ALL_DONE
