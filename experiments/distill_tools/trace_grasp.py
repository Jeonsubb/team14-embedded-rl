"""한 회차 단계별 추적: diag_grasp와 같은 환경. 사용: trace_grasp.py <kit> <model> <seed> <x,y> [step]  (TEACHER_TF, STALL_HOLD_S)"""
import sys, os, numpy as np
KIT = sys.argv[1]; sys.path.insert(0, KIT); sys.path.insert(0, "/tmp/pp_scripts")
import torch; torch.set_num_threads(1)
from stable_baselines3 import SAC
import src.env as E, goal_tf, edge_expert
model = SAC.load(sys.argv[2], device="cpu"); sd = int(sys.argv[3]); pt = None if sys.argv[4] == "none" else tuple(map(float, sys.argv[4].split(","))); every = int(sys.argv[5]) if len(sys.argv) > 5 else 5
if os.environ.get("OFFICIAL_ENV"):
    env = E.PickPlaceEnv(action_mode="ee_delta", obs_mode="dict", vision_mode="exact_xy", curriculum_scale=1.0, episode_duration_s=30.0,
                         xy_noise_std_m=0.0, obs_delay_steps=0, obs_delay_max=0, camera_stride_max=1, q_noise_std_rad=0.0)
else: env = E.PickPlaceEnv(action_mode="ee_delta", obs_mode="dict", vision_mode="exact_xy", curriculum_scale=1.0, reverse_prob=0.0, episode_duration_s=30.0,
                     xy_noise_std_m=0.003, obs_delay_steps=1, obs_delay_max=2, camera_stride_max=2, occlusion_prob=0.1, parallax_scale=1.0,
                     q_noise_std_rad=0.003, domain_rand=True, dr_level=2)
yaw = float(np.random.default_rng(sd + 777).uniform(-np.pi, np.pi))
obs, _ = env.reset(seed=sd, options=None if pt is None else {"placement": (pt[0], pt[1], yaw)})
TF = os.environ.get("TEACHER_TF", ""); n = 0
st_hist = []; st_n = 0; st_until = -1
while env.data.time < float(os.environ.get("EVAL_T", "12")):
    jaw = float(env.data.qpos[5]); sc = 0.0
    if os.environ.get("STALL_HOLD_S"):
        ee_now = env.kin.fk(env.data.qpos[:5].copy())[0]; st_hist = (st_hist + [ee_now.copy()])[-20:]; st_n += 1
        if st_n <= st_until and jaw < 0.35: st_until = st_n - 1
        if len(st_hist) == 20 and jaw > 0.40 and st_n > st_until and float(np.max(np.linalg.norm(np.array(st_hist) - st_hist[-1], axis=1))) < 0.003:
            st_until = st_n + int(20 * float(os.environ["STALL_HOLD_S"])); st_hist = []
        sc = 1.0 if st_n <= st_until else 0.0
    o = obs
    if TF: o = {"actor": goal_tf.tf(obs["actor"][None], TF)[0], "critic": obs["critic"]}
    with torch.no_grad():
        ot, _ = model.policy.obs_to_tensor(o); mu, ls, _ = model.actor.get_action_dist_params(ot)
        act = torch.tanh(mu + sc * torch.exp(ls) * torch.randn_like(mu))[0].numpy()
    if os.environ.get("EXPERT") in ("2", "3"):
        act, ex = edge_expert.apply(obs["actor"], act, os.environ["EXPERT"])
    else:
        ex = bool(os.environ.get("EXPERT")) and edge_expert.active(obs["actor"])
        if ex: act = edge_expert.act(obs["actor"])
    if n % every == 0:
        q = env.data.qpos[:6]; ee = env.kin.fk(q[:5])[0]; _, _, gm, _ = env.kin.jaw_pads(q); c = env.data.geom_xpos[env.cube_gid]
        a = o["actor"]
        print(f"t {env.data.time:5.2f} jaw {q[5]:.2f} q {np.round(q[:5],2)} ee {np.round(ee*1000).astype(int)} gm-c {np.round((gm-c)*1000).astype(int)} "
              f"obs_rel_gap {np.round(a[34:36]*150).astype(int)} act {np.round(act,2)} sc {sc:.0f} ex {int(ex)} lift {(c[2]-env.floor_z-env.cube_half[2])*1000:.0f}")
    obs, _, term, trunc, _ = env.step(act); n += 1
    if term or trunc: break
