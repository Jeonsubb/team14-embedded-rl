#!/usr/bin/env bash
# 접힌 자세 시작 시뮬레이션으로 공식 Seed 0~9를 평가한다 (최종 정책 fold9 = hs_c).
# 사용: bash sim_fold/eval_final.sh [모델 zip] [결과 json] [영상 mp4]
#   bash sim_fold/eval_final.sh                                        # 최종 정책 policy/hs_c.zip, 영상 없음
#   bash sim_fold/eval_final.sh policy/hs_c.zip eval/my.json my.mp4     # 제출 영상과 같은 영상
#   bash sim_fold/eval_final.sh policy/dst16_c.zip eval/fold8.json      # 비교용 fold8
# SB3 모델 zip은 저장소의 policy/에 있다 (hs_c, dst16_c, dst8_0, dst7_3, dst6_0, zpp7).
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"
TOP="$(dirname "$HERE")"
abspath() { case "$1" in /*) echo "$1" ;; *) echo "$PWD/$1" ;; esac; }
MODEL="$(abspath "${1:-$TOP/policy/hs_c.zip}")"
OUT="$(abspath "${2:-$TOP/eval/my_final_eval.json}")"
REC="${3:-}"
[ -n "$REC" ] && REC="$(abspath "$REC")"

# sim_fold는 상위 폴더와 같은 MuJoCo 모델을 쓴다
[ -e "$HERE/models" ] || ln -s ../models "$HERE/models" 2>/dev/null || cp -R "$TOP/models" "$HERE/models"

cd "$HERE"
# FOLD_P=1               : 모든 회차를 실물 시작 자세 근처의 접힌 자세, 빈 집게에서 시작
# OBS_NORM_ORIG=1        : 관측 정규화는 원래 관절 범위를 쓴다 (jetson_kit_fold9 manifest의 obs_norm과 같음)
# EE_NEAR_BASE_Z_SLOPE=2 : 로봇 바로 앞 최저 높이 제한 (manifest의 ee_near_base와 같음)
# EE_PITCH_HIGH_RAD=0.88 : 집게 기울기 상한 (학습 범위와 같음)
# IK_RETRY=1             : 접힌 자세 근처에서 IK가 관절 한계에 묶이면 고정 시작값에서 한 번 더 푼다 (jetson_kit_fold9/kinematics.py와 같음)
export OMP_NUM_THREADS=1 FOLD_P=1 OBS_NORM_ORIG=1 EE_NEAR_BASE_Z_SLOPE=2.0 EE_PITCH_HIGH_RAD=0.88 IK_RETRY=1
if [ -n "$REC" ]; then
  python -m src.evaluate --model "$MODEL" --suite submission --out "$OUT" --record "$REC"
else
  python -m src.evaluate --model "$MODEL" --suite submission --out "$OUT"
fi
