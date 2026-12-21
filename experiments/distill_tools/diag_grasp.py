"""12-11 밤: 집게를 닫는 순간마다 집게 중점-큐브 위치 차이와 결과(들어 올렸는지)를 기록.
사용: diag_grasp.py <kit> <model> <out.jsonl> <seed0> <n_per_pt>  MAP_PTS="x,y;..." (작업판 m), OFFICIAL_ENV=1이면 잡음·DR 없음
실행기 규칙: STALL_HOLD_S(멈춤 탐색). 기록: 닫힘 사건마다 (gap-cube xy mm, 정책 좌표), gap z-큐브 z, 집게 닫는 축과 큐브 면 각도, 큐브 위치, 2.5초 안에 1 cm 들었는지, 닫힌 턱 각도"""
import sys, os, json, numpy as np
from multiprocessing import Pool
os.environ.setdefault("OMP_NUM_THREADS", "1")
KIT = sys.argv[1]; sys.path.insert(0, KIT)
def run(args):
    mp, sd, pt = args
    import torch; torch.set_num_threads(1)
    from stable_baselines3 import SAC
    import src.env as E
    model = SAC.load(mp, device="cpu")
    if os.environ.get("OFFICIAL_ENV"):
        env = E.PickPlaceEnv(action_mode="ee_delta", obs_mode="dict", vision_mode="exact_xy", curriculum_scale=1.0, episode_duration_s=30.0,
                             xy_noise_std_m=0.0, obs_delay_steps=0, obs_delay_max=0, camera_stride_max=1, q_noise_std_rad=0.0)
    else:
        env = E.PickPlaceEnv(action_mode="ee_delta", obs_mode="dict", vision_mode="exact_xy", curriculum_scale=1.0, reverse_prob=0.0, episode_duration_s=30.0,
                             xy_noise_std_m=0.003, obs_delay_steps=1, obs_delay_max=2, camera_stride_max=2, occlusion_prob=0.1, parallax_scale=1.0,
                             q_noise_std_rad=0.003, domain_rand=True, dr_level=2)
    yaw = float(np.random.default_rng(sd + 777).uniform(-np.pi, np.pi))
    obs, _ = env.reset(seed=sd, options=None if pt is None else {"placement": (pt[0], pt[1], yaw)})
    cube0 = env.data.geom_xpos[env.cube_gid][:2].copy()
    ev = []; prev_jaw = float(env.data.qpos[5]); armed = prev_jaw > 0.45; pend = []
    st_hist = []; st_n = 0; st_until = -1; lifted_any = False
    T = float(os.environ.get("EVAL_T", "20"))
    TF = os.environ.get("TEACHER_TF", "")
    if TF: sys.path.insert(0, "/tmp/pp_scripts"); import goal_tf
    EXP = bool(os.environ.get("EXPERT"))
    if EXP: sys.path.insert(0, "/tmp/pp_scripts"); import edge_expert
    n_exp = 0
    while env.data.time < T - 1e-9:
        jaw = float(env.data.qpos[5]); sc = 0.0
        if os.environ.get("STALL_HOLD_S"):
            ee_now = env.kin.fk(env.data.qpos[:5].copy())[0]; st_hist = (st_hist + [ee_now.copy()])[-20:]; st_n += 1
            if st_n <= st_until and jaw < 0.35: st_until = st_n - 1
            if len(st_hist) == 20 and jaw > 0.40 and st_n > st_until and float(np.max(np.linalg.norm(np.array(st_hist) - st_hist[-1], axis=1))) < 0.003:
                st_until = st_n + int(20 * float(os.environ["STALL_HOLD_S"])); st_hist = []
            sc = 1.0 if st_n <= st_until else 0.0
        if TF: obs = {"actor": goal_tf.tf(obs["actor"][None], TF)[0], "critic": obs["critic"]}
        if sc > 0:
            with torch.no_grad():
                ot, _ = model.policy.obs_to_tensor(obs); mu, ls, _ = model.actor.get_action_dist_params(ot)
                act = torch.tanh(mu + torch.exp(ls) * torch.randn_like(mu))[0].numpy()
        else:
            act, _ = model.predict(obs, deterministic=True)
        if EXP and os.environ.get("EXPERT") in ("2", "3"):
            act, _u = edge_expert.apply(obs["actor"], act, os.environ["EXPERT"]); n_exp += int(_u)
        elif EXP and edge_expert.active(obs["actor"]):
            act = edge_expert.act(obs["actor"]); n_exp += 1
        obs, _, term, trunc, _ = env.step(act)
        q = env.data.qpos[:6].copy(); jaw = float(q[5]); t = float(env.data.time)
        c = env.data.geom_xpos[env.cube_gid].copy(); lift = float(c[2] - env.floor_z - env.cube_half[2])
        if jaw > 0.45: armed = True
        if armed and jaw < 0.40:  # 닫힘 사건
            armed = False
            _, _, gm, _ = env.kin.jaw_pads(q)
            ee, app, cls, _ = env.kin.fk(q[:5])
            cr = env.data.geom_xmat[env.cube_gid].reshape(3, 3)
            ang = float(np.degrees(np.arctan2(cls[1], cls[0]) - np.arctan2(cr[1, 0], cr[0, 0])))
            ang = (ang + 45.0) % 90.0 - 45.0
            pend.append({"t": t, "d": [float((gm[0] - c[0]) * 1000), float((gm[1] - c[1]) * 1000), float((gm[2] - c[2]) * 1000)], "ang": ang,
                         "cube": [float(c[0] * 1000), float(c[1] * 1000)], "ee": [float(ee[0] * 1000), float(ee[1] * 1000), float(ee[2] * 1000)],
                         "res": None, "jaw_min": jaw})
        for p in pend:
            if p["res"] is None:
                p["jaw_min"] = min(p["jaw_min"], jaw)
                if lift > 0.01: p["res"] = True
                elif t > p["t"] + 2.5: p["res"] = False
        if lift > 0.01: lifted_any = True
        if lifted_any and all(p["res"] is not None for p in pend): break
        if term or trunc: break
    for p in pend:
        if p["res"] is None: p["res"] = False
    return {"seed": sd, "pt": None if pt is None else list(pt), "cube0": [float(cube0[0] * 1000), float(cube0[1] * 1000)], "events": pend, "lifted": lifted_any, "n_exp": n_exp}
if __name__ == "__main__":
    mp, out = sys.argv[2], sys.argv[3]; s0, n = int(sys.argv[4]), int(sys.argv[5])
    pts = [tuple(map(float, p.split(","))) for p in os.environ["MAP_PTS"].split(";")] if os.environ.get("MAP_PTS") else [None]
    jobs = [(mp, s0 + i * 1000 + k, pt) for i, pt in enumerate(pts) for k in range(n)]
    with Pool(int(os.environ.get("EVAL_POOL", "16"))) as p: res = p.map(run, jobs, chunksize=1)
    with open(out, "w") as f:
        for r in res: f.write(json.dumps(r) + "\n")
    ev = [e for r in res for e in r["events"]]
    print(f"회차 {len(res)}, 들어 올림 {sum(r['lifted'] for r in res)}, 닫힘 사건 {len(ev)} (성공 {sum(e['res'] for e in ev)})")
