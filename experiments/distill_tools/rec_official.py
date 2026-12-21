"""12-11 저녁: 공식 조건(DR 없음) 회차를 굴려 증류용 원래 관측을 기록. 사용: rec_official.py <kit> <model> <seeds a-b> <out_dir>
 TEACHER_TF가 있으면 원래 정책+변환(선생)으로 굴린다."""
import sys, os, numpy as np
from multiprocessing import Pool
os.environ.setdefault("OMP_NUM_THREADS", "1")
KIT = sys.argv[1]; sys.path.insert(0, KIT); sys.path.insert(0, "/tmp/pp_scripts")
def run(args):
    mp, sd, od = args
    import torch; torch.set_num_threads(1)
    from stable_baselines3 import SAC
    import src.env as E, goal_tf
    model = SAC.load(mp, device="cpu"); spec = os.environ.get("TEACHER_TF", "")
    env = E.PickPlaceEnv(action_mode="ee_delta", obs_mode="dict", vision_mode="exact_xy", curriculum_scale=1.0, episode_duration_s=30.0,
                         xy_noise_std_m=0.0, obs_delay_steps=0, obs_delay_max=0, camera_stride_max=1, q_noise_std_rad=0.0)
    obs, info = env.reset(seed=sd); R = []
    while True:
        R.append(obs["actor"].copy())
        oi = {"actor": goal_tf.tf(obs["actor"][None], spec)[0], "critic": obs["critic"]} if spec else obs
        act, _ = model.predict(oi, deterministic=True)
        obs, r, term, trunc, info = env.step(act)
        if term or trunc: break
    ok = bool(info.get("is_success"))
    np.savez_compressed(os.path.join(od, f"ep_off_{sd}.npz"), obs=np.array(R, dtype=np.float32), meta=np.array([sd, float(ok), np.nan]))
    return ok
if __name__ == "__main__":
    a, b = map(int, sys.argv[3].split("-")); od = sys.argv[4]; os.makedirs(od, exist_ok=True)
    with Pool(int(os.environ.get("EVAL_POOL", "10"))) as p: res = p.map(run, [(sys.argv[2], sd, od) for sd in range(a, b + 1)])
    print(f"기록 공식 조건 {sum(res)}/{len(res)} -> {od}")
