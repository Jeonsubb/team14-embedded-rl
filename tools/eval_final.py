"""실물 채점처럼 끝 상태로 판정하는 평가 (시뮬의 '목표 근처에서 다시 들면 무효' 규칙 없이).
 (A) 실행기 성공 정지: 쥐었다가(턱<0.35가 0.5초) 큐브 중심이 목표 안 + 턱>=0.45가 1초 이어지면 멈춤 -> 그때 밑면이 목표 안이면 성공
 (B) 정지 없이 30초: 30초 때 밑면이 목표 안, 바닥에 놓임, 로봇이 닿지 않음
사용: REALFT_POST_S=40 eval_final.py <kit> <model> <seeds a-b> <dr>"""
import sys, os, numpy as np
from multiprocessing import Pool
os.environ.setdefault("OMP_NUM_THREADS", "1")
assert float(os.environ.get("REALFT_POST_S", "0")) >= 30.0
KIT = sys.argv[1]; sys.path.insert(0, KIT)
def run(args):
    mp, sd, dr = args
    import torch; torch.set_num_threads(1)
    from stable_baselines3 import SAC
    import src.env as E
    model = SAC.load(mp, device="cpu")
    env = E.PickPlaceEnv(action_mode="ee_delta", obs_mode="dict", vision_mode="exact_xy", curriculum_scale=1.0, reverse_prob=0.0, episode_duration_s=30.0,
                         xy_noise_std_m=0.003, obs_delay_steps=1, obs_delay_max=2, camera_stride_max=2, occlusion_prob=0.1, parallax_scale=1.0,
                         q_noise_std_rad=0.003, domain_rand=bool(dr), dr_level=2)
    obs, info = env.reset(seed=sd)
    g = env.goal.center[:2]; hw = env.goal.half_width
    hold_n = 0; was_holding = False; rel_n = 0; a_res = None; sim_succ = False
    def fp_ok():
        s = env.last_state
        return bool(s.overhang <= 1e-9 and (not s.robot_contact) and s.cube_xyz[2] < env.floor_z + float(env.cube_half[2]) + 0.002)
    while float(env.data.time) < 30.0 - 1e-9:
        act, _ = model.predict(obs, deterministic=True)
        obs, _, term, trunc, info = env.step(act)
        s = env.last_state; jaw = float(env.data.qpos[5])
        sim_succ = sim_succ or env._post_until is not None
        if a_res is None:
            hold_n = hold_n + 1 if jaw < 0.35 else 0
            was_holding = was_holding or hold_n >= 10
            in_c = bool(np.all(np.abs(s.cube_xyz[:2] - g) <= hw)) and s.cube_xyz[2] < env.floor_z + 0.03
            rel_n = rel_n + 1 if (was_holding and in_c and jaw >= 0.45) else 0
            if rel_n >= 20: a_res = fp_ok()
        if not np.isfinite(s.cube_xyz).all() or abs(s.cube_xyz[1]) > 0.25: break
    b_res = fp_ok()
    return sd, bool(a_res), b_res, sim_succ
if __name__ == "__main__":
    mp = sys.argv[2]; a, b = map(int, sys.argv[3].split("-")); dr = int(sys.argv[4])
    with Pool(int(os.environ.get("EVAL_POOL", "8"))) as p: res = p.map(run, [(mp, sd, dr) for sd in range(a, b + 1)])
    n = len(res)
    print(f"(A) 실행기 성공 정지 {sum(r[1] for r in res)}/{n} | (B) 정지 없이 30초 끝 상태 {sum(r[2] for r in res)}/{n} | 시뮬 성공 판정 {sum(r[3] for r in res)}/{n}", flush=True)
