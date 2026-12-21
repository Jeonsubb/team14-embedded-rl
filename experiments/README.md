# 실험 도구와 실물 기록 (`experiments/`)

보고서의 비교실험과 수치를 만든 도구, 그리고 실물 시험 기록이다. 최종 정책을 실행하는 데는 필요 없다. 보고서의 절마다 어느 파일을 썼는지는 [`docs/REPORT_EVIDENCE.md`](../docs/REPORT_EVIDENCE.md)에 정리했다.

| 폴더 | 내용 |
|---|---|
| [`distill_tools/`](distill_tools) | 증류 1~3차(`distill_train.py`, 선생 규칙 `edge_expert.py`, `rec_t7.sh`, `dst7.sh`, `dst8.sh`), 시작 구역 격자 평가(`eval_map.py`, `map_run.sh`), 실행기 패치 시도(`patch_*.py`), 12-19 실물 분석 |
| [`distill_tools/v19_viaready/`](distill_tools/v19_viaready) | fold8 준비 자세 경유 증류 (`rec_vr.sh`, `dst10.sh`, `distill_train_vr.py`) |
| [`distill_tools/v20_hold_shift/`](distill_tools/v20_hold_shift) | fold9 놓기 위치 증류(`fold10.sh`, `goal_tf.py`), NumPy 내보내기(`export_npz.py`, `apply_kit.sh`), 12-20 A·B 비교 분석(`f9ana.py`, `f9jump.py`) |
| [`eval_tools/`](eval_tools) | 시뮬레이션 1020회 평가(`ev17.sh`), 하네스 묶음 실행과 요약(`hall.sh`, `hext.sh`, `hsum.py`), 실행기 정리 전후 동작 비교(`eq_batch.sh`, `eq_cmp.py`) |
| [`kit_tools/`](kit_tools) | 실행기에서 쓰지 않는 규칙 지우기(`strip_rules.py`), A 키트에서 B 키트 만들기(`make_yolo_kit.sh`) |
| [`real_log_analysis/`](real_log_analysis) | 실물 기록 분석: 카메라 추정과 집게 FK 비교(`camtrack.py`, `estcam.py`), 놓은 큐브 각도(`finalyaw.py`), 멈춤 탐색 발동 횟수(`stall_count.py`) 등 |
| [`real_logs/`](real_logs) | 실물 시험 실행 기록 CSV 171개 (2026-12-10 v11부터 2026-12-20 fold9 A·B까지) |

이 폴더의 스크립트는 작업할 때 `/tmp/pp_diag`, `/tmp/hs` 같은 작업 폴더와 노트북의 절대 경로를 그대로 썼다. 다시 돌리려면 경로를 바꿔야 한다.
