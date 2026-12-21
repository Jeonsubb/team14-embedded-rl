#!/bin/zsh
# jetson_kit_fold9 (YOLO + OpenCV HSV) -> jetson_kit_fold9_yolo (YOLO만): 실행기 기본 인식 방식만 다름
set -e
R=/Users/jeondonghun/embeded/team14-embedded-rl; A=$R/jetson_kit_fold9; B=$R/jetson_kit_fold9_yolo
rm -rf $B; mkdir -p $B
(cd $A && git -C $R ls-files jetson_kit_fold8 | sed 's#jetson_kit_fold8/##' | while read f; do mkdir -p $B/$(dirname $f); cp -p $A/$f $B/$f; done)
cp -p $A/models/actor_weights_dst17a.npz $B/models/ 2>/dev/null || true
sed -i '' 's/^VISION_MODE_DEFAULT = "yolo_hsv"$/VISION_MODE_DEFAULT = "yolo"/' $B/jetson_runner.py
grep -q '^VISION_MODE_DEFAULT = "yolo"$' $B/jetson_runner.py
diff <(sed 's/^VISION_MODE_DEFAULT = .*//' $A/jetson_runner.py) <(sed 's/^VISION_MODE_DEFAULT = .*//' $B/jetson_runner.py) && echo "runner differs only in VISION_MODE_DEFAULT"
ls $B $B/models
