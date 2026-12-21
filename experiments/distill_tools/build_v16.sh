#!/bin/zsh
# 12-11 밤: v16 키트 만들기 (v15 폴더 복사 + 가중치 교체 + 실행기 멈춤 판정 변형). 사용: build_v16.sh <tag(dst8_X)>
set -e
T=$1; TK=/Users/jeondonghun/embeded/emb_tp_v4_team_kit; PY=/Users/jeondonghun/embeded/.venv/bin/python
V=$TK/jetson_kit_pos_preview_v16
[ -e $V ] && { echo "이미 있음: $V" >&2; exit 1; }
cp -R $TK/jetson_kit_pos_preview_v15 $V; rm -rf $V/__pycache__
cp /tmp/pp_diag/kit_$T/models/actor_weights.npz $V/models/actor_weights.npz
$PY -I /tmp/pp_scripts/patch_stop_mode.py $V/jetson_runner.py
D=/Users/jeondonghun/embeded/emb_tp_v4_realft/runs/distill/$T.zip; [ -e $D ] || cp /tmp/pp_diag/$T.zip $D
echo "built $V"
