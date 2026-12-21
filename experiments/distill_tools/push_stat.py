"""공식 조건(정책만)에서 처음 들어 올릴 때까지 큐브가 밀린 거리. 사용: push_stat.py <model> <a-b>"""
import sys, os, numpy as np
from multiprocessing import Pool
os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path.insert(0, "/Users/jeondonghun/embeded/emb_tp_v4_realft")
def run(a):
    mp, sd = a
    import torch; torch.set_num_threads(1)
    from stable_baselines3 import SAC
    import src.env as E
    m = SAC.load(mp, device="cpu")
    env = E.PickPlaceEnv(action_mode="ee_delta", obs_mode="dict", vision_mode="exact_xy", curriculum_scale=1.0, episode_duration_s=30.0,
                         xy_noise_std_m=0.0, obs_delay_steps=0, obs_delay_max=0, camera_stride_max=1, q_noise_std_rad=0.0)
    obs, _ = env.reset(seed=sd); c0 = env.data.geom_xpos[env.cube_gid][:2].copy()
    while True:
        act, _ = m.predict(obs, deterministic=True); obs, _, te, tr, info = env.step(act)
        c = env.data.geom_xpos[env.cube_gid]
        if c[2] - env.floor_z - env.cube_half[2] > 0.01: return sd, float(np.linalg.norm(c[:2] - c0) * 1000), float(c0[1] * 1000)
        if te or tr: return sd, float("nan"), float(c0[1] * 1000)
if __name__ == "__main__":
    a, b = map(int, sys.argv[2].split("-"))
    with Pool(16) as p: R = p.map(run, [(sys.argv[1], s) for s in range(a, b + 1)])
    d = np.array([r[1] for r in R]); y = np.array([r[2] for r in R]); ok = ~np.isnan(d)
    print(f"{os.path.basename(sys.argv[1])}: 들어 올림 {ok.sum()}/{len(R)}, 밀린 거리 중앙 {np.median(d[ok]):.1f} mm, 평균 {d[ok].mean():.1f}, >30mm {np.sum(d[ok]>30)}, >50mm {np.sum(d[ok]>50)} | 왼쪽(y>40) 평균 {d[ok & (y>40)].mean():.1f} ({np.sum(ok & (y>40))}회) | 오른쪽(y<-40) 평균 {d[ok & (y<-40)].mean():.1f}")
