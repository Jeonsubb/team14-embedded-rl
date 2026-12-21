"""시작 구역 지도 평가 (12-11 낮): 자리마다 여러 번 돌려 실행기 성공 정지(A)와 놓은 위치를 자세히 기록한다.
 A: 쥐었다가(턱<0.35가 0.5초) 큐브 중심이 목표 안 + 턱>=0.45가 1초 -> 멈춤, 그때 밑면이 목표 안이면 성공 (eval_final.py와 같음)
 멈춤 탐색은 실행기와 같다(발동 뒤 이력 초기화).
사용: eval_map.py <kit> <model> <out.jsonl> <seed0> <n_per_pt>
 MAP_PTS="x,y;x,y;..." (작업판 m): 자리마다 n_per_pt번, yaw는 시드별 균등 난수 (YAW_FIX면 고정)
 MAP_PTS가 없으면 env 기본 뽑기로 n_per_pt번
 EVAL_T (기본 30), STALL_HOLD_S, STOCH 등은 eval_final.py와 같음"""
import sys, os, json, numpy as np
from multiprocessing import Pool
os.environ.setdefault("OMP_NUM_THREADS", "1")
assert float(os.environ.get("REALFT_POST_S", "0")) >= 30.0
KIT = sys.argv[1]; sys.path.insert(0, KIT)


def run(args):
    mp, sd, pt = args
    import torch; torch.set_num_threads(1)
    from stable_baselines3 import SAC
    import src.env as E
    model = SAC.load(mp, device="cpu")
    if os.environ.get("OFFICIAL_ENV"):  # 12-11 밤: 공식 제출 조건(잡음·DR 없음) + 실행기 규칙(멈춤 탐색, 성공 정지)
        env = E.PickPlaceEnv(action_mode="ee_delta", obs_mode="dict", vision_mode="exact_xy", curriculum_scale=1.0, episode_duration_s=30.0,
                             xy_noise_std_m=0.0, obs_delay_steps=0, obs_delay_max=0, camera_stride_max=1, q_noise_std_rad=0.0)
    else:
        env = E.PickPlaceEnv(action_mode="ee_delta", obs_mode="dict", vision_mode="exact_xy", curriculum_scale=1.0, reverse_prob=0.0, episode_duration_s=30.0,
                         xy_noise_std_m=0.003, obs_delay_steps=1, obs_delay_max=2, camera_stride_max=2, occlusion_prob=0.1, parallax_scale=1.0,
                         q_noise_std_rad=0.003, domain_rand=True, dr_level=2)
    opts = None
    if pt is not None:
        yaw = float(os.environ["YAW_FIX"]) if os.environ.get("YAW_FIX") else float(np.random.default_rng(sd + 777).uniform(-np.pi, np.pi))
        opts = {"placement": (pt[0], pt[1], yaw)}
    obs, info = env.reset(seed=sd, options=opts)
    g = env.goal.center[:2].copy(); hw = env.goal.half_width; R = env.goal.rotation[:2, :2]
    cube0 = env.data.geom_xpos[env.cube_gid][:2].copy()
    hold_n = 0; was_holding = False; rel_n = 0; a_res = None; sim_succ = False
    t_grasp = None; t_lift = None; t_stop = None; stop = None; max_lift = 0.0; n_regrasp = 0; prev_hold = False
    def fp_ok():
        s = env.last_state
        return bool(s.overhang <= 1e-9 and (not s.robot_contact) and s.cube_xyz[2] < env.floor_z + float(env.cube_half[2]) + 0.002)
    def place_info():
        s = env.last_state
        d = R.T @ (s.cube_xyz[:2] - g)  # 목표 좌표계
        cr = env.data.geom_xmat[env.cube_gid].reshape(3, 3)
        yaw_c = float(np.arctan2(cr[1, 0], cr[0, 0]))
        yaw_g = float(np.arctan2(env.goal.rotation[1, 0], env.goal.rotation[0, 0]))
        yr = (np.degrees(yaw_c - yaw_g) + 45.0) % 90.0 - 45.0
        return {"dx": float(d[0] * 1000), "dy": float(d[1] * 1000), "yaw": float(yr), "margin": float(s.margin * 1000),
                "z": float((s.cube_xyz[2] - env.floor_z) * 1000), "robot_contact": bool(s.robot_contact)}
    REL = []; LIFT_REC = {}; CLOSE_GAP = [None, None]
    APPR = {"zmax": 0.0, "t_above": None, "t_close": None, "t_x24": None}  # 12-12 저녁: 접근 구간 시간 진단
    INH = {"n": 0, "t0": None, "n_obs": 0}  # 12-12 저녁: 쥔 채 목표 안(실제 |d|<=8 mm, 바닥)에 내려놓고 턱을 닫고 있는 걸음 수 / 관측 기준(|goal_rel_cube|<=8 mm)
    st_hist = []; st_n = 0; st_until = -1; st_cnt = 0; near_rel = False; st_closed = False; was_holding_lifted = False
    T_END = float(os.environ.get("EVAL_T", "30.0"))
    # 12-11 저녁: 실행기 정지 판정에 쓰는 큐브 추정 오차 (회차마다 고정, mm): STOP_EST_BIAS="bx,by", STOP_EST_SD="sx,sy"
    _rb = np.random.default_rng(sd + 999)
    est_off = (np.array(list(map(float, os.environ.get("STOP_EST_BIAS", "0,0").split(",")))) + np.array(list(map(float, os.environ.get("STOP_EST_SD", "0,0").split(",")))) * _rb.standard_normal(2)) * 1e-3
    TF_SPEC = os.environ.get("TEACHER_TF", "")
    if TF_SPEC:
        sys.path.insert(0, "/tmp/pp_scripts"); import goal_tf
    REC = [] if os.environ.get("REC_DIR") else None
    REC_AFTER = float(os.environ.get("REC_AFTER_S", "1.0"))
    while float(env.data.time) < T_END - 1e-9:
        _sc = float(os.environ.get("STOCH_SCALE", "0"))
        if os.environ.get("STALL_HOLD_S"):
            ee_now = env.kin.fk(env.data.qpos[:5].copy())[0]
            st_hist = (st_hist + [ee_now.copy()])[-20:]; st_n += 1
            _jw = float(env.data.qpos[5]); _lifted = float(env.last_state.cube_xyz[2] - env.floor_z - env.cube_half[2]) > 0.01 if env.last_state is not None else False
            # STALL_CLOSED: 쥐었는데(턱 < 0.35) 들지 못한 채 1초 멈춰도 탐색 (그 탐색은 턱이 닫혀 있어도 끊지 않음)
            _cl = bool(os.environ.get("STALL_CLOSED")) and _jw < 0.35 and not _lifted and not was_holding_lifted
            if st_n <= st_until and _jw < 0.35 and not st_closed: st_until = st_n - 1
            if len(st_hist) == 20 and (_jw > 0.40 or _cl) and st_n > st_until and float(np.max(np.linalg.norm(np.array(st_hist) - st_hist[-1], axis=1))) < 0.003:
                st_closed = _cl
                st_until = st_n + int(20 * float(os.environ["STALL_HOLD_S"])); st_cnt += 1; st_hist = []
            _sc = 1.0 if st_n <= st_until else 0.0
        # NEAR_STOCH: 쥔 큐브가 목표 근처(관측 42 > NEAR_THR)이고 아직 놓기 전이면 정책 분포에서 뽑는다 (실행기에서도 가능)
        if os.environ.get("NEAR_STOCH") and a_res is None and was_holding and not near_rel and float(obs["actor"][42]) > float(os.environ.get("NEAR_THR", "-0.5")):
            _sc = max(_sc, float(os.environ["NEAR_STOCH"]))
        obs_in = obs
        if REC is not None: REC.append(obs["actor"].copy())
        if TF_SPEC:  # 12-11 저녁: 목표 관측 변환을 거친 정책 (증류 선생)
            obs_in = {"actor": goal_tf.tf(obs["actor"][None], TF_SPEC)[0], "critic": obs["critic"]}
        if _sc > 0:
            with torch.no_grad():
                ot, _ = model.policy.obs_to_tensor(obs_in)
                mu, ls, _ = model.actor.get_action_dist_params(ot)
                act = torch.tanh(mu + _sc * torch.exp(ls) * torch.randn_like(mu))[0].numpy()
        else:
            act, _ = model.predict(obs_in, deterministic=not bool(os.environ.get("STOCH")))
        if os.environ.get("EXPERT") in ("2", "3", "4", "5", "6", "7"):  # 12-11 밤: 오른쪽 가장자리 접근 잔차 보정 (+3: 회복) (증류 선생)
            sys.path.insert(0, "/tmp/pp_scripts"); import edge_expert
            act, _ = edge_expert.apply(obs["actor"], act, os.environ["EXPERT"])
        _jaw_prev = float(env.data.qpos[5])
        obs, _, term, trunc, info = env.step(act)
        s = env.last_state; jaw = float(env.data.qpos[5]); t = float(env.data.time)
        if t_lift is None:
            _ea = env.kin.fk(env.data.qpos[:5].copy())[0]
            APPR["zmax"] = max(APPR["zmax"], float(_ea[2]) * 1000)
            if APPR["t_x24"] is None and float(_ea[0]) >= 0.24: APPR["t_x24"] = t
            if APPR["t_above"] is None and float(np.linalg.norm(_ea[:2] - s.cube_xyz[:2])) < 0.015: APPR["t_above"] = t
            if APPR["t_close"] is None and _jaw_prev >= 0.45 > jaw: APPR["t_close"] = t
        # 12-12: 닫기 시작(턱 0.45 아래로) 순간의 실제 큐브-집게 중점 (들 때 기록에 붙임)
        if _jaw_prev >= 0.45 > jaw and t_lift is None:
            _gm0 = env.kin.jaw_pads(env.data.qpos.copy())[2]
            CLOSE_GAP[:] = ((s.cube_xyz[:2] - _gm0[:2]) * 1000).round(1).tolist()
        # 12-12 새벽 놓기 진단: 쥐고 있다가 턱이 0.45를 넘는 순간의 실제·관측 오차 (목표 좌표계 아님, 로봇 좌표, mm)
        if a_res is None and was_holding and _jaw_prev < 0.45 <= jaw and len(REL) < 3:
            _o = obs["actor"]; _true = (s.cube_xyz[:2] - g) * 1000; _obs = -_o[39:41] * 0.2 * 1000
            _cr = env.data.geom_xmat[env.cube_gid].reshape(3, 3)
            REL.append({"t": t, "true": _true.round(1).tolist(), "obs": _obs.round(1).tolist(), "lift": round(lift * 1000, 1) if False else round(float(s.cube_xyz[2] - env.floor_z - env.cube_half[2]) * 1000, 1),
                        "ez": round(float((_o[20] + 1) * 0.5 * (0.145 - 0.0095) + 0.0095) * 1000, 1), "lead": (_o[27:30] * 30).round(1).tolist(),
                        "gap": (_o[34:36] * 150).round(1).tolist(), "yaw": round(float((np.degrees(np.arctan2(_cr[1, 0], _cr[0, 0])) + 45) % 90 - 45), 1),
                        "stale": (np.asarray(env.last_valid_xy) * 1000 - s.cube_xyz[:2] * 1000).round(1).tolist()})
        sim_succ = sim_succ or env._post_until is not None
        if a_res is None and jaw < 0.35 and was_holding:
            _dl = R.T @ (s.cube_xyz[:2] - g)
            _on = float(s.cube_xyz[2] - env.floor_z - env.cube_half[2]) < 0.003
            if _on and float(np.max(np.abs(_dl))) <= 0.008:
                INH["n"] += 1
                if INH["t0"] is None: INH["t0"] = t
            if _on and float(np.max(np.abs(obs["actor"][39:41]))) * 0.2 <= 0.008: INH["n_obs"] += 1
        lift = float(s.cube_xyz[2] - env.floor_z - env.cube_half[2])
        if a_res is None:
            hold_n = hold_n + 1 if jaw < 0.35 else 0
            holding = hold_n >= 10
            if holding and not prev_hold:
                n_regrasp += 1
                if t_grasp is None: t_grasp = t
            prev_hold = holding
            was_holding = was_holding or holding
            if was_holding and jaw >= 0.45 and s.cube_xyz[2] < env.floor_z + 0.03: near_rel = True
            if near_rel and jaw < 0.35: near_rel = False
            if was_holding and lift > 0.01 and t_lift is None:
                t_lift = t
                _gm = env.kin.jaw_pads(env.data.qpos.copy())[2]
                _crl = env.data.geom_xmat[env.cube_gid].reshape(3, 3)
                LIFT_REC.update({"jaw": round(jaw, 4), "q5obs": round(float((obs["actor"][5] + 1) * 0.5 * 0.70 + 0.02), 4),
                                 "cyaw": round(float(np.degrees(np.arctan2(_crl[1, 0], _crl[0, 0]))), 1), "q0": round(float(env.data.qpos[0]), 4)})
                LIFT_REC.update({"close_gap": list(CLOSE_GAP), "true_gap": ((s.cube_xyz[:2] - _gm[:2]) * 1000).round(1).tolist(), "obs_gap": (obs["actor"][34:36] * 150).round(1).tolist(),
                                 "cube_xy": (s.cube_xyz[:2] * 1000).round(1).tolist()})
            if was_holding and lift > 0.01: was_holding_lifted = True
            max_lift = max(max_lift, lift)
            in_c = bool(np.all(np.abs(R.T @ (s.cube_xyz[:2] + est_off - g)) <= hw - float(os.environ.get("STOP_SHRINK_M", "0")))) and s.cube_xyz[2] < env.floor_z + 0.03
            rel_n = rel_n + 1 if (was_holding and in_c and jaw >= 0.45) else 0
            # 12-12 STOP_MODE=2: 중심이 (반폭 - STOP_FAST_M) 안이면 바로, 아니면 EE가 STOP_RET_Z 위로 물러났거나 STOP_LONG_N 걸음 열려 있을 때 멈춤
            _stop_ok = rel_n >= 20
            if _stop_ok and os.environ.get("STOP_MODE") == "2":
                _fast = bool(np.all(np.abs(R.T @ (s.cube_xyz[:2] + est_off - g)) <= hw - float(os.environ.get("STOP_FAST_M", "0.009"))))
                _ez = float(env.kin.fk(env.data.qpos[:5].copy())[0][2])
                _stop_ok = _fast or _ez > float(os.environ.get("STOP_RET_Z", "0.06")) or rel_n >= int(os.environ.get("STOP_LONG_N", "60"))
            if _stop_ok:
                a_res = fp_ok(); t_stop = t; stop = place_info()
        if not np.isfinite(s.cube_xyz).all() or abs(s.cube_xyz[1]) > 0.25: break
        if REC is not None and t_stop is not None and t > t_stop + REC_AFTER: break  # 기록 모드: 실행기가 멈추는 시점 뒤로는 필요 없음
    end = place_info()
    if REC is not None and len(REC):
        np.savez_compressed(os.path.join(os.environ["REC_DIR"], f"ep_{sd}.npz"), obs=np.array(REC, dtype=np.float32),
                            meta=np.array([sd, float(bool(a_res)), (stop or {}).get("margin", np.nan)], dtype=np.float64))
    if a_res: kind = "ok"
    elif a_res is not None: kind = "place_out"  # 중심은 목표 안인데 밑면이 넘침 (또는 로봇 접촉)
    elif t_grasp is None: kind = "no_grasp"
    elif t_lift is None: kind = "no_lift"
    else: kind = "carry_or_place"
    return {"seed": sd, "pt": (None if pt is None else [pt[0], pt[1]]), "cube0": [float(cube0[0] * 1000), float(cube0[1] * 1000)],
            "A": bool(a_res), "kind": kind, "t_grasp": t_grasp, "t_lift": t_lift, "t_stop": t_stop, "n_grasp": n_regrasp,
            "stall": st_cnt, "appr": APPR, "inh": INH, "rel": REL, "liftrec": LIFT_REC, "stop": stop, "end": end, "B": fp_ok(), "sim": bool(sim_succ)}


if __name__ == "__main__":
    mp, out = sys.argv[2], sys.argv[3]; s0, n = int(sys.argv[4]), int(sys.argv[5])
    pts = [tuple(map(float, p.split(","))) for p in os.environ["MAP_PTS"].split(";")] if os.environ.get("MAP_PTS") else [None]
    jobs = []
    for i, pt in enumerate(pts):
        for k in range(n):
            jobs.append((mp, s0 + i * 1000 + k, pt))
    with Pool(int(os.environ.get("EVAL_POOL", "8"))) as p:
        res = p.map(run, jobs, chunksize=1)
    with open(out, "a") as f:
        for r in res:
            r["tag"] = os.environ.get("MAP_TAG", "")
            f.write(json.dumps(r) + "\n")
    ok = sum(r["A"] for r in res)
    print(f"MAP {os.environ.get('MAP_TAG','')} A {ok}/{len(res)}", flush=True)
