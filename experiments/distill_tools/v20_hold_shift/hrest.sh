#!/bin/zsh
# fold10 남은 하네스: hs_c 두 가지 먼저, 그다음 hs_b YOLO+HSV
PY=/Users/jeondonghun/embeded/.venv/bin/python; D=/tmp/pp_diag
K=/tmp/rl_ana/kit_hsc; rm -rf $K; cp -R /Users/jeondonghun/embeded/team14-embedded-rl/jetson_kit_fold9 $K; rm -rf $K/logs $K/__pycache__
(cd /tmp && $PY /tmp/hs/export_npz.py $D/hs_c.zip $K/models/actor_weights.npz $K/models/actor_weights.npz | tail -1)
OUT=/tmp/rl_ana/hhscy LABEL=hscy KIT=$K HOLD_SHIFT_MM=0 VISION=yolo P=16 zsh /tmp/rl_ana/hall.sh
OUT=/tmp/rl_ana/hhsch LABEL=hsch KIT=$K HOLD_SHIFT_MM=0 VISION=yolo_hsv P=16 zsh /tmp/rl_ana/hall.sh
OUT=/tmp/rl_ana/hhsbh LABEL=hsbh KIT=/tmp/rl_ana/kit_hsb HOLD_SHIFT_MM=0 VISION=yolo_hsv P=16 zsh /tmp/rl_ana/hall.sh
cd /tmp/rl_ana && $PY hsum.py hyo:yo hyo0:yo0 hhsv:f8s hhsv0:f80 hhsay:hsay hhsah:hsah hhsby:hsby hhsbh:hsbh hhscy:hscy hhsch:hsch 2>&1 | grep -v changed
echo HREST_DONE
