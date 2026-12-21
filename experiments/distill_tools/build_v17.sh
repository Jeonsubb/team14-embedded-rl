#!/bin/zsh
# 12-12 저녁: v17 키트(v16 + 실행기 --loop-dt hybrid)와 fold7(fold6 + 같은 패치) 만들기. 가중치·설정은 그대로.
set -e
TK=/Users/jeondonghun/embeded/emb_tp_v4_team_kit; PY=/Users/jeondonghun/embeded/.venv/bin/python
V=$TK/jetson_kit_pos_preview_v17; F=$TK/jetson_kit_fold_preview; B=/Users/jeondonghun/embeded/emb_tp_v4_fold/kit_backups/fold6
[ -e $V ] && { echo "이미 있음: $V" >&2; exit 1; }
[ -e $B ] && { echo "이미 있음: $B" >&2; exit 1; }
mkdir -p $B; cp -R $F $B/jetson_kit_fold_preview; cp $TK/emb_tp_v4_fold_preview.zip $B/; rm -rf $B/jetson_kit_fold_preview/__pycache__
cp -R $TK/jetson_kit_pos_preview_v16 $V; rm -rf $V/__pycache__ $F/__pycache__
$PY -I /tmp/pp_scripts/patch_loop_dt.py $V/jetson_runner.py hybrid
$PY -I /tmp/pp_scripts/patch_loop_dt.py $F/jetson_runner.py hybrid
$PY -m py_compile $V/jetson_runner.py $F/jetson_runner.py
echo "built $V, patched $F, backup $B"
