# 보고서 근거 자료

최종 보고서의 각 절이 어떤 코드, 모델, 평가 결과, 실물 기록에 근거하는지 정리한다. 경로는 저장소 최상위 기준이고, `experiments/`는 표에서 `exp/`로 줄여 적었다.

## 실물 시험 기록 (`experiments/real_logs/`)

실행기가 회차마다 남긴 CSV이다. 한 줄에 시각, 단계, 인식 결과, 큐브 추정 위치, 집게 FK 위치, 관절값, 관절 명령, 루프 시간, 쥠 판정이 들어 있다.

| 폴더 | 보고서 11장의 행 | 회차 |
|---|---|---:|
| [`2026-12-20_fold9_A`](../experiments/real_logs/2026-12-20_fold9_A) | fold9 A 키트 (최종) | 47 |
| [`2026-12-20_fold9_B`](../experiments/real_logs/2026-12-20_fold9_B) | fold9 B 키트 | 47 |
| [`2026-12-19_fold8`](../experiments/real_logs/2026-12-19_fold8) | fold8 | 19 |
| [`2026-12-19_fold7_carry_rule`](../experiments/real_logs/2026-12-19_fold7_carry_rule) | fold7 + 운반 규칙 (시험 후 되돌림) | 12 |
| [`2026-12-19_fold7_occlusion_fix`](../experiments/real_logs/2026-12-19_fold7_occlusion_fix) | fold7 + 가림 수정 | 15 |
| [`2026-12-19_fold7`](../experiments/real_logs/2026-12-19_fold7) | fold7 | 10 |
| [`2026-12-10_v11`](../experiments/real_logs/2026-12-10_v11) | v11 | 21 |

- 기록이 비어 있는 중단 회차는 뺐으므로, 폴더마다 회차 수가 보고서 11장 표와 같다.
- 파일 이름의 시각은 Jetson 시계 기준이라 한국 시각보다 14시간 늦다.
- 2026-12-08 v5 시험(3회)은 어느 기록 파일이 보고서의 3회에 해당하는지 확인할 수 없어 넣지 않았다.
- 시험 영상은 용량 때문에 넣지 않았다.
- v5와 v11 키트는 커밋 `e12454b`, `c3d16ab`의 `jetson_kit/`에 남아 있다.

## 절별 근거

| 보고서 | 내용 | 관련 코드·자료 |
|---|---|---|
| 2~6장 | 시스템 구성, 관측·행동·보상, 실물 대응 | `src/env.py`, `src/reward.py`, `src/task_metrics.py`, `src/kinematics.py`, `src/asymmetric_policy.py`, `config/`, `jetson_kit_fold9/jetson_runner.py`, `jetson_kit_fold9/vision.py`, `jetson_kit_fold9/arm_io_node.py`, 실물 측정값(손목 회전 안전 범위, 관절 영점 차이 등)을 모은 `data/collect_lab410.py`와 측정 요약 `data/README.md` |
| 7장 | SAC 학습, 실물 조건 이어 학습, 증류 | `scripts/`, `docs/TRAINING.md`, `exp/distill_tools/`(증류 1~3차), `exp/distill_tools/v19_viaready/`(fold8), `exp/distill_tools/v20_hold_shift/`(fold9), `policy/` |
| 8.1 | zpp7 대 증류 모델 격자 평가 | `exp/distill_tools/eval_map.py`, `map_run.sh`, `map_sum.py`, `s1_run.sh`, `corner_map.sh`, `cand_map.sh`, `policy/zpp7.zip`, `dst6_0.zip`, `dst7_3.zip`, `dst8_0.zip` |
| 8.2 | v17 대 fold7 시작 방식 | `jetson_kit/`(v17), `jetson_kit_fold/`(fold7), `tools/fake_ros_sim.py`, `exp/distill_tools/build_v17.sh` |
| 8.3 | fold7 대 fold8 | `exp/distill_tools/v19_viaready/eval_map.py`, `sw_sum.py`(낮게 지나간 회차, 닫기 전 민 회차), `eval/fold7_dst8_0_fold_seed0_9.json`, `eval/final_dst16_c_fold_seed0_9.json` |
| 8.4 | fold8 대 fold9 | 시뮬레이션 1020회 `exp/eval_tools/ev17.sh`, `exp/distill_tools/v20_hold_shift/e17sum.py`. 하네스 166회 `exp/eval_tools/hall.sh`, `hsum.py`, `exp/distill_tools/v20_hold_shift/hext2.sh`, `hext2_run.sh`, `hrest.sh`. 실물 `exp/real_logs/2026-12-19_fold8`, `2026-12-20_fold9_A`, 분석 `exp/distill_tools/v20_hold_shift/f9ana.py`, `f9ana2.py` |
| 8.5 | A 키트 대 B 키트 | `jetson_kit_fold9/`, `jetson_kit_fold9_yolo/`, `exp/kit_tools/make_yolo_kit.sh`, `exp/real_logs/2026-12-20_fold9_A`, `2026-12-20_fold9_B`, 분석 `exp/distill_tools/v20_hold_shift/f9ana.py`, `f9ana2.py`, `f9jump.py`(쥐기 전 추정 튐), `f9trace.py` |
| 8.6 | 관절 상태 대기열과 루프 주기 | `jetson_kit_fold9/jetson_runner.py`의 `JS_QUEUE_DEPTH`와 루프 주기 계산, `exp/distill_tools/patch_loop_dt.py`, `rd_harness.sh`, `hy_harness.sh`, `rd_place.sh`, `tools/fake_ros_sim.py` |
| 9.1 | 이어 학습 붕괴 | `src/train.py`(BC 항 `BC_W`, 정책으로 채운 초기 버퍼 `WARMUP_WITH_POLICY`, Actor 고정 `ACTOR_FREEZE_STEPS`), `scripts/run_realft.sh`, `docs/TRAINING.md` |
| 9.2 | 손목과 팔이 큐브를 가림 | `jetson_kit_fold9/jetson_runner.py`(쥔 동안 FK 추적, 면적 거르기, 빈 집게 복구), `exp/distill_tools/patch_occl.py`, `holdjump.py`, `exp/real_log_analysis/camtrack.py`, `estcam.py`, `exp/real_logs/2026-12-19_fold7`, `2026-12-19_fold7_occlusion_fix` |
| 9.3 | 밑면이 목표 밖으로 넘침 | 증류 1~3차(`exp/distill_tools/rec_states.sh`, `rec_t7.sh`, `rec_t8.sh`, `dst7.sh`, `dst8.sh`, `goal_tf.py`, `edge_expert.py`), 놓기·쥐기 진단 `rel_sum.py`, `diag_grasp.py`, `grasps.py`, `gapmid.py`, 하네스 놓기 여유 `harness_place.py`, `place_batch_sum.py`, `pb_margin.py` |
| 9.4 | 먼 오른쪽 구석 | `exp/distill_tools/edge_expert.py`(가장자리 보정과 회복 동작 선생), `grasp_tf.sh`, `corner_map.sh`, `ex_eval.sh`, `ex_quick.sh`, `tools/edge_batch.sh`, 멈춤 탐색 발동 횟수 `exp/real_log_analysis/stall_count.py`, `exp/real_logs/2026-12-10_v11` |
| 9.5 | 실행기 규칙을 되돌림 | `exp/distill_tools/patch_carry.py`(먼저 들어 올리기, 운반 높이 하한), `patch_sweep.py`, `liftoff.py`, `carry.py`, `exp/real_log_analysis/liftcmp.py`, `cmdfk.py`, `exp/real_logs/2026-12-19_fold7_carry_rule`, 규칙 삭제 `exp/kit_tools/strip_rules.py`, 삭제 전후 비교 `exp/eval_tools/eq_batch.sh`, `eq_cmp.py` |
| 9.6 | 오른쪽 큐브를 옆으로 쓸어 맞춤 | `exp/distill_tools/v19_viaready/`(`rec_vr.sh`, `dst10.sh`, `distill_train_vr.py`), `v19_viaready/sw_sum.py`, `exp/distill_tools/sweep.py` |
| 9.7 | 놓는 위치를 학습으로 보정 | `exp/distill_tools/v20_hold_shift/`(`fold10.sh`, `teach.sh`, `goal_tf.py`의 `radial_shift`, `distill_train_vr.py`의 `HS_R`), 실행기 상수 제거 `strip_shift.py`, 키트 적용 `apply_kit.sh`, 놓은 위치 분석 `exp/distill_tools/placebias.py`, `real_final_pos.py`, `v20_hold_shift/f9ana.py` |
| 10장 | 시뮬레이션 결과 | `sim_fold/eval_final.sh`, `policy/hs_c.zip`, `eval/final_hs_c_fold_seed0_9.json` |
| 11~12장 | 실물 시험 결과와 남은 한계 | `exp/real_logs/` 전체, 분석 `exp/distill_tools/v20_hold_shift/f9ana.py`, `f9ana2.py`, `f9jump.py`, `exp/distill_tools/finalpos.py`, `real_final_pos.py` |
| 13장 | 팀원별 산출물 | 위 표의 코드와 실물 데이터 수집 스크립트 `data/collect_lab410.py`, `jetson_kit_fold9/calibrate_arm_camera.py`, `calibrate_homography.py`, `camera_io.py`, `hardware_interface.py`, `jetson_kit_fold9/config/homography_lab410_20261208_raw.json`(작업판 터치 보정 원자료), `tools/fake_ros_sim.py` |
