# 정책 모델 (`policy/`)

Stable-Baselines3 SAC 모델 파일이다. 시뮬레이션 평가(`sim_fold/eval_final.sh`)와 증류의 선생·시작점으로 쓴다. Jetson 실물 키트는 이 파일 대신 Actor만 NumPy로 내보낸 `models/actor_weights.npz`를 쓴다.

| 파일 | 단계 | 쓰인 곳 | 공식 Seed 0~9 결과 |
|---|---|---|---|
| `hs_c.zip` | 놓기 위치 증류 (fold9, **최종**) | `jetson_kit_fold9/`, `jetson_kit_fold9_yolo/` | [`final_hs_c_fold_seed0_9.json`](../eval/final_hs_c_fold_seed0_9.json) |
| `dst16_c.zip` | 준비 자세 경유 증류 (fold8) | `jetson_kit_fold8/`, hs_c의 선생이자 시작점 | [`final_dst16_c_fold_seed0_9.json`](../eval/final_dst16_c_fold_seed0_9.json) |
| `dst8_0.zip` | 증류 3차 (fold7) | `jetson_kit_fold/`, `jetson_kit/`(v17), dst16_c의 선생 | [`fold7_dst8_0_fold_seed0_9.json`](../eval/fold7_dst8_0_fold_seed0_9.json), [`ready_dst8_0_seed0_9.json`](../eval/ready_dst8_0_seed0_9.json) |
| `dst7_3.zip` | 증류 2차 | dst8_0의 시작점 | |
| `dst6_0.zip` | 증류 1차 | dst7_3의 시작점 | |
| `zpp7.zip` | 증류 전 마지막 SAC (실물 조건 이어 학습) | dst6_0의 시작점 | [`v10_zpp7_150k_seed0_9.json`](../eval/v10_zpp7_150k_seed0_9.json) |

`zpp7.zip`은 학습 기록의 `runs/v4_realft_zpp7/ckpt_150000.zip`과 같은 파일이다. 파일 이름에 `fold`가 붙은 평가는 접힌 자세 시작이고, 나머지는 준비 자세 시작이다.

```bash
bash sim_fold/eval_final.sh policy/hs_c.zip eval/my_eval.json my_eval.mp4
```
