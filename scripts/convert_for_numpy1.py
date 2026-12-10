"""numpy 2.x 에서 저장된 SAC 모델(zip)을 numpy 1.26.4 환경에서도 읽히도록 다시 저장한다.

동봉 모델은 numpy 2.5 에서 저장되어, 수업 지정 버전(numpy 1.26.4)에서는
    ModuleNotFoundError: No module named 'numpy._core.numeric'
오류로 SAC.load 가 실패한다. 실패하는 항목은 관측/행동 공간과 마지막 관측값뿐이고
신경망 가중치(policy.pth)는 문제가 없으므로, 그 항목만 현재 환경에서 새로 만들어 끼워 넣는다.

사용법 (numpy 1.26.4 환경에서 실행):
    python3 scripts/convert_for_numpy1.py pretrained/v4/stage3_dr_best.zip
    → pretrained/v4/stage3_dr_best_np1.zip 생성
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from stable_baselines3 import SAC  # noqa: E402

from src.env import PickPlaceEnv  # noqa: E402


def convert(src: Path, dst: Path) -> None:
    env = PickPlaceEnv(action_mode="ee_delta", obs_mode="dict")
    model = SAC.load(
        src,
        device="cpu",
        custom_objects={
            "observation_space": env.observation_space,
            "action_space": env.action_space,
            "_last_obs": None,
            "_last_episode_starts": None,
            "_last_original_obs": None,
        },
    )
    model.save(dst)
    env.close()
    print(f"저장: {dst}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("models", nargs="+", type=Path)
    args = parser.parse_args()
    for path in args.models:
        convert(path, path.with_name(path.stem + "_np1.zip"))
