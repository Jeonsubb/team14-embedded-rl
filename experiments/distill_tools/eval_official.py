"""공식 제출 조건(src.evaluate --suite submission과 같은 환경 인자)으로 시드를 평가한다. 사용: eval_official.py <kit> <model> <seeds a-b>"""
import sys, os, numpy as np
from multiprocessing import Pool
os.environ.setdefault("OMP_NUM_THREADS", "1")
KIT = sys.argv[1]; sys.path.insert(0, KIT)
def run(args):
    mp, sd = args
    import torch; torch.set_num_threads(1)
    from stable_baselines3 import SAC
    import src.env as E
    model = SAC.load(mp, device="cpu")
    env = E.PickPlaceEnv(action_mode="ee_delta", obs_mode="dict", vision_mode="exact_xy", curriculum_scale=1.0, episode_duration_s=30.0,
                         xy_noise_std_m=0.0, obs_delay_steps=0, obs_delay_max=0, camera_stride_max=1, q_noise_std_rad=0.0)
    obs, info = env.reset(seed=sd)
    while True:
        act, _ = model.predict(obs, deterministic=True)
        obs, r, term, trunc, info = env.step(act)
        if term or trunc: return sd, bool(info.get("is_success")), info.get("stage"), float(info.get("elapsed_s", 0))
if __name__ == "__main__":
    a, b = map(int, sys.argv[3].split("-"))
    with Pool(10) as p: res = p.map(run, [(sys.argv[2], sd) for sd in range(a, b + 1)])
    print(f"공식 조건 성공 {sum(r[1] for r in res)}/{len(res)} | 실패 {[(r[0], r[2]) for r in res if not r[1]]}")
