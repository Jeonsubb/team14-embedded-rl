"""12-11 밤: 한 회차를 사건 단위로 추적 (eval_map과 같은 환경·멈춤 탐색·EXPERT). 사용: ev_trace.py <kit> <model> <seed> <x,y|none>  (OFFICIAL_ENV, EXPERT, EVAL_T)
출력: 턱 닫힘/열림, 들림/내려앉음 시각마다 큐브-목표(목표 좌표 mm), 큐브 높이, EE 높이, 큐브 yaw(목표 기준, 90° 접기), 쥔 큐브-집게 중점 오프셋"""
import sys, os, numpy as np
KIT = sys.argv[1]; sys.path.insert(0, KIT); sys.path.insert(0, "/tmp/pp_scripts")
import torch; torch.set_num_threads(1)
from stable_baselines3 import SAC
import src.env as E
mp = sys.argv[2]; sd = int(sys.argv[3]); pt = None if sys.argv[4] == "none" else tuple(map(float, sys.argv[4].split(",")))
model = SAC.load(mp, device="cpu")
if os.environ.get("OFFICIAL_ENV"):
    env = E.PickPlaceEnv(action_mode="ee_delta", obs_mode="dict", vision_mode="exact_xy", curriculum_scale=1.0, episode_duration_s=30.0,
                         xy_noise_std_m=0.0, obs_delay_steps=0, obs_delay_max=0, camera_stride_max=1, q_noise_std_rad=0.0)
else:
    env = E.PickPlaceEnv(action_mode="ee_delta", obs_mode="dict", vision_mode="exact_xy", curriculum_scale=1.0, reverse_prob=0.0, episode_duration_s=30.0,
                         xy_noise_std_m=0.003, obs_delay_steps=1, obs_delay_max=2, camera_stride_max=2, occlusion_prob=0.1, parallax_scale=1.0,
                         q_noise_std_rad=0.003, domain_rand=True, dr_level=2)
opts = None
if pt is not None:
    yaw = float(np.random.default_rng(sd + 777).uniform(-np.pi, np.pi)); opts = {"placement": (pt[0], pt[1], yaw)}
obs, _ = env.reset(seed=sd, options=opts)
g = env.goal.center[:2].copy(); R = env.goal.rotation[:2, :2]
EXP = os.environ.get("EXPERT", "")
if EXP: import edge_expert
st_hist = []; st_n = 0; st_until = -1
prev = None; t_end = float(os.environ.get("EVAL_T", "30")); n = 0
def state():
    s = env.last_state; c = env.data.geom_xpos[env.cube_gid]; q = env.data.qpos[:6]
    d = R.T @ (c[:2] - g); cr = env.data.geom_xmat[env.cube_gid].reshape(3, 3)
    yg = float(np.arctan2(env.goal.rotation[1, 0], env.goal.rotation[0, 0])); yc = float(np.arctan2(cr[1, 0], cr[0, 0]))
    yr = (np.degrees(yc - yg) + 45.0) % 90.0 - 45.0
    _, _, gm, _ = env.kin.jaw_pads(q); ee = env.kin.fk(q[:5])[0]
    lift = float(c[2] - env.floor_z - env.cube_half[2])
    return dict(d=d * 1000, lift=lift * 1000, ee_z=ee[2] * 1000, yaw=yr, off=(c[:2] - gm[:2]) * 1000, jaw=float(q[5]), ov=float(s.overhang * 1000) if s else 0.0,
                contact=(bool(s.fixed_contact), bool(s.moving_contact)) if s else (False, False))
print(f"seed {sd} pt {pt} 큐브 시작 {np.round(env.data.geom_xpos[env.cube_gid][:2]*1000)} 목표 {np.round(g*1000)}")
while env.data.time < t_end - 1e-9:
    jaw = float(env.data.qpos[5]); sc = 0.0
    ee_now = env.kin.fk(env.data.qpos[:5].copy())[0]; st_hist = (st_hist + [ee_now.copy()])[-20:]; st_n += 1
    if st_n <= st_until and jaw < 0.35: st_until = st_n - 1
    if len(st_hist) == 20 and jaw > 0.40 and st_n > st_until and float(np.max(np.linalg.norm(np.array(st_hist) - st_hist[-1], axis=1))) < 0.003:
        st_until = st_n + 60; st_hist = []; print(f"  t {env.data.time:5.2f} [멈춤 탐색 3초]")
    sc = 1.0 if st_n <= st_until else 0.0
    with torch.no_grad():
        ot, _ = model.policy.obs_to_tensor(obs); mu, ls, _ = model.actor.get_action_dist_params(ot)
        act = torch.tanh(mu + sc * torch.exp(ls) * torch.randn_like(mu))[0].numpy()
    a_pol = act.copy()
    if EXP: act, used = edge_expert.apply(obs["actor"], act, EXP)
    o_ = obs["actor"]
    obs, _, te, tr, info = env.step(act); n += 1
    s = state(); t = float(env.data.time)
    ev = []
    if prev is not None:
        if prev["jaw"] >= 0.35 and s["jaw"] < 0.35: ev.append("닫힘")
        if prev["jaw"] < 0.45 and s["jaw"] >= 0.45: ev.append("열림")
        if prev["lift"] <= 10 and s["lift"] > 10: ev.append("들림")
        if prev["lift"] > 3 and s["lift"] <= 3: ev.append("내려앉음")
        if (int(t * 20) % int(float(os.environ.get("EVERY_S", "0")) * 20 or 10**9)) == 0: ev.append("·")
    if ev and os.environ.get("SHOW_OBS"):
        print(f"      obs d(목표-큐브) ({o_[39]*200:+5.1f},{o_[40]*200:+5.1f}) lead ({o_[27]*30:+4.1f},{o_[28]*30:+4.1f},{o_[29]*30:+4.1f}) 정책 {np.round(a_pol,2)} 규칙후 {np.round(act,2)}")
    if ev:
        print(f"  t {t:5.2f} {'/'.join(ev):6s} 큐브-목표 ({s['d'][0]:+5.0f},{s['d'][1]:+5.0f}) 높이 {s['lift']:4.0f} EE z {s['ee_z']:4.0f} yaw {s['yaw']:+4.0f} 큐브-집게중점 ({s['off'][0]:+4.0f},{s['off'][1]:+4.0f}) 턱 {s['jaw']:.2f} 접촉 {int(s['contact'][0])}{int(s['contact'][1])} 넘침 {s['ov']:.1f}")
    prev = s
    if te or tr: break
print(f"끝 t {env.data.time:.1f} 큐브-목표 ({s['d'][0]:+.0f},{s['d'][1]:+.0f}) 높이 {s['lift']:.0f} yaw {s['yaw']:+.0f} 넘침 {s['ov']:.1f}")
