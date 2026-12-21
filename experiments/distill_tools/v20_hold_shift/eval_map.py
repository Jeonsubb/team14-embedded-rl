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
    mp, sd, pt = args[:3]
    if len(args) > 3 and args[3] is not None:  # 12-20 새벽: 작업마다 잡음 시드 (JOBS의 세 번째 칸)
        os.environ["NOISE_SEED"] = str(args[3])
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
    if os.environ.get("NOISE_SEED"):  # 12-20 새벽 자기 모방: 같은 시드를 확률 정책으로 여러 번 (잡음만 다르게)
        torch.manual_seed(sd * 7919 + int(os.environ["NOISE_SEED"]))
    if os.environ.get("STRESS_KP"):  # 12-19 밤 스트레스 시험: 어깨·팔꿈치 서보 힘을 줄여 실물처럼 들기가 늦게 따라오게 한다
        _sk = float(os.environ["STRESS_KP"])
        for _j in (1, 2):
            env.model.actuator_gainprm[_j, 0] *= _sk; env.model.actuator_biasprm[_j, 0] *= _sk; env.model.actuator_biasprm[_j, 1] *= _sk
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
    VR = {"on": bool(os.environ.get("VIA_READY")) and bool(getattr(env, "_fold_start", False)), "ph": 0, "t": None,
          "tol": float(os.environ.get("VR_TOL", "0.008")), "qd": float(os.environ.get("VR_QD", "0.05")), "k": float(os.environ.get("VR_K", "1.0")), "dag": bool(os.environ.get("DAGGER")), "th": float(os.environ.get("VR_TH", "0.1")), "nosettle": bool(os.environ.get("VR_NOSETTLE"))}
    if VR["on"]:
        _qr = env.ready_q.copy()
        if os.environ.get("VIRT_REAL_READY", "0") == "1": _qr[0] = float(_qr[0]) - float(getattr(env, "_virt_vr", 0.0))
        _fr = env.kin.fk(_qr[:5]); VR["ee"] = _fr[0].copy(); VR["pitch"] = float(np.clip(np.arcsin(np.clip(-_fr[1][2], -1, 1)), env.ee_pitch_low, env.ee_pitch_high))
        VR["grip"] = float(np.clip(2.0 * (float(_qr[5]) - 0.04) / (0.68 - 0.04) - 1.0, -1, 1))
        VR["q0"] = env.data.qpos[:6].copy(); VR["q1"] = _qr.copy()
        _vm = np.asarray(env.base_max_vel, dtype=np.float64)[:5] * float(os.environ.get("VR_VSCALE", "0.95"))
        VR["T"] = float(np.max(np.abs(VR["q1"][:5] - VR["q0"][:5]) / _vm))
        VR["state"] = bool(os.environ.get("VR_STATE")); VR["w2"] = (1.0 / _vm) ** 2; VR["ho"] = float(os.environ.get("VR_HO", "0"))
        VR["q0n"] = np.array([float(_qr[0]), -1.67, 1.48, 1.15, float(_qr[4]), float(VR["q0"][5])])
        _Tn = float(np.max(np.abs(VR["q1"][:5] - VR["q0n"][:5]) / _vm)); VR["lead_s"] = float(os.environ.get("VR_LEAD_S", "0.4")) / _Tn
    RACT = []; RPH = []
    # 12-19 밤 LP 선생(fold9): 쥔 직후 턱 정착 대기 -> 수직으로 먼저 들기 -> 높게 운반 -> 목표 근처 재상승 제한. 지표 LPM
    LP = {"on": bool(os.environ.get("LP_TEACHER")), "z1": float(os.environ.get("LP_Z1", "0.034")), "zc": float(os.environ.get("LP_ZC", "0.045")),
          "zn": float(os.environ.get("LP_ZN", "0")), "near": float(os.environ.get("LP_NEAR", "0.055")), "xy": float(os.environ.get("LP_XY", "0.2")),
          "qd": float(os.environ.get("LP_QD", "0.15")), "corner": float(os.environ.get("LP_CORNER", "0.17")), "cf": float(os.environ.get("LP_CARRY_FAR", "0.065")), "n": 0}
    LPM = {"c0": None, "t_c": None, "drag": None, "t_c2l": None, "carry_z": [], "near_zmax": 0.0, "jaw_l": None, "corner": 0}
    SWD = {"emax": 0.0, "vmax": 0.0, "over": 0, "over_zmin": 1.0, "gp": None, "tp": 0.0, "push": 0.0}
    # 12-11 저녁: 실행기 정지 판정에 쓰는 큐브 추정 오차 (회차마다 고정, mm): STOP_EST_BIAS="bx,by", STOP_EST_SD="sx,sy"
    _rb = np.random.default_rng(sd + 999)
    est_off = (np.array(list(map(float, os.environ.get("STOP_EST_BIAS", "0,0").split(",")))) + np.array(list(map(float, os.environ.get("STOP_EST_SD", "0,0").split(",")))) * _rb.standard_normal(2)) * 1e-3
    TF_SPEC = os.environ.get("TEACHER_TF", "")
    if TF_SPEC:
        sys.path.insert(0, "/tmp/pp_scripts"); import goal_tf
    REC = [] if os.environ.get("REC_DIR") else None
    # 12-20 fold10: 실행기 --hold-shift-mm와 같은 쥔 큐브 보정 선생 (HOLD_SHIFT_M, m). 쥔 판정도 실행기와 같게: 두 턱 접촉 + 턱 0.075~0.30이 5걸음(0.25 s) -> 켬, 턱 <0.075 또는 >0.35 -> 끔
    HS_R = float(os.environ.get("HOLD_SHIFT_M", "0")); HS = {"on": False, "cnt": 0, "n": 0}; RHF = []
    if HS_R > 0: sys.path.insert(0, "/tmp/pp_scripts"); import goal_tf as _gtf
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
            _sc = max(_sc, 1.0) if st_n <= st_until else _sc  # 12-20: STOCH_SCALE를 덮어쓰지 않음
        # NEAR_STOCH: 쥔 큐브가 목표 근처(관측 42 > NEAR_THR)이고 아직 놓기 전이면 정책 분포에서 뽑는다 (실행기에서도 가능)
        if os.environ.get("NEAR_STOCH") and a_res is None and was_holding and not near_rel and float(obs["actor"][42]) > float(os.environ.get("NEAR_THR", "-0.5")):
            _sc = max(_sc, float(os.environ["NEAR_STOCH"]))
        _s_h = env.last_state; _jh = float(env.data.qpos[5])
        # 쥔 판정 (12-20 수정): 시뮬 공식 환경은 쥔 턱 각도가 0.06 rad 안팎이라 실행기 턱 범위(0.075~0.30, 실물 쥠 0.12)를 쓰면 쥔 상태를 놓친다.
        # 그래서 물리 상태로 판정: 두 턱 접촉이 5걸음(0.25 s) -> 켬. 끔: 턱 > 0.35 (놓음, 실행기와 같음) 또는 접촉 없이 5걸음 + 턱이 쥔 각도+0.05 이하 (빠짐)
        _bh = bool(_s_h is not None and _s_h.fixed_contact and _s_h.moving_contact)
        if not HS["on"]:
            HS["cnt"] = HS["cnt"] + 1 if _bh else 0
            if HS["cnt"] >= 5: HS["on"] = True; HS["lost"] = 0; HS["jref"] = _jh
        else:
            HS["jref"] = min(HS["jref"], _jh); HS["lost"] = 0 if _bh else HS["lost"] + 1
            if _jh > 0.35 or (HS["lost"] >= 5 and _jh <= HS["jref"] + 0.05):
                HS["on"] = False; HS["cnt"] = 0
        obs_in = obs
        if REC is not None: REC.append(obs["actor"].copy())
        if REC is not None: RHF.append(int(HS["on"]))
        if os.environ.get("HS_DEBUG") and _jh < 0.5: print(f"HSDBG t{float(env.data.time):5.2f} jaw {_jh:.3f} fc{int(bool(_s_h and _s_h.fixed_contact))}{int(bool(_s_h and _s_h.moving_contact))} on{int(HS['on'])} cnt{HS['cnt']}", flush=True)
        if TF_SPEC:  # 12-11 저녁: 목표 관측 변환을 거친 정책 (증류 선생)
            obs_in = {"actor": goal_tf.tf(obs["actor"][None], TF_SPEC)[0], "critic": obs["critic"]}
        if HS_R > 0 and HS["on"]:
            obs_in = {"actor": _gtf.radial_shift(obs_in["actor"][None], np.array([1]), HS_R)[0], "critic": obs["critic"]}; HS["n"] += 1
        if _sc > 0:
            with torch.no_grad():
                ot, _ = model.policy.obs_to_tensor(obs_in)
                mu, ls, _ = model.actor.get_action_dist_params(ot)
                act = torch.tanh(mu + _sc * torch.exp(ls) * torch.randn_like(mu))[0].numpy()
        else:
            act, _ = model.predict(obs_in, deterministic=not bool(os.environ.get("STOCH")))
        if os.environ.get("EXPERT") in ("2", "3", "4", "5", "6", "7", "8"):  # 12-11 밤: 오른쪽 가장자리 접근 잔차 보정 (+3: 회복) (증류 선생)
            sys.path.insert(0, "/tmp/pp_scripts"); import edge_expert
            act, _ = edge_expert.apply(obs["actor"], act, os.environ["EXPERT"])
        a_teach = None
        if VR["on"] and VR["ph"] == 0:
            # 12-19 v2: 관절 공간 등속 보간(실행기 [UNFOLD]처럼 모든 관절이 함께 도착)을 따라 EE·집게 각도 명령을 낸다
            if VR["state"]:  # 12-19 v3: 시간 대신 현재 관절의 경로 진행도(명목 접힌 자세 -> 준비 자세 직선에 투영) + 앞서 보기
                _dq = VR["q1"][:5] - VR["q0n"][:5]; _w2 = VR["w2"]
                _ss = float(np.clip(np.dot((env.data.qpos[:5] - VR["q0n"][:5]) * _w2, _dq) / np.dot(_dq * _w2, _dq), 0.0, 1.0))
                _sv = min(1.0, _ss + VR["lead_s"])
                _qd_ = VR["q0n"] + _sv * (VR["q1"] - VR["q0n"])
            else:
                _tn = float(env.data.time) + 0.05
                _sv = min(1.0, _tn / VR["T"])
                _qd_ = VR["q0"] + _sv * (VR["q1"] - VR["q0"])
            _fd = env.kin.fk(_qd_[:5]); _pd = float(np.clip(np.arcsin(np.clip(-_fd[1][2], -1, 1)), env.ee_pitch_low, env.ee_pitch_high))
            a_teach = np.zeros(5, dtype=np.float32)
            a_teach[:3] = np.clip((_fd[0] - env.ee_cmd) / env.ee_delta_xyz, -1, 1)
            a_teach[3] = np.clip((_pd - env.pitch_cmd) / env.ee_delta_pitch, -1, 1)
            a_teach[4] = VR["grip"]
            if VR["state"] and VR["ho"] > 0:  # 12-19 v4: 넘겨주기도 자세 기준 (선생 기록·DAgger 기록이 같은 조건)
                _done = (_ss >= VR["ho"] and float(np.linalg.norm(env.ee_cmd - VR["ee"])) < 0.002 and abs(env.pitch_cmd - VR["pitch"]) < 0.01) \
                    or float(env.data.time) > VR["T"] + 2.0
            else:
                _done = _sv >= 1.0 and float(np.linalg.norm(env.ee_cmd - VR["ee"])) < 0.001 and abs(env.pitch_cmd - VR["pitch"]) < 0.005 \
                    and (VR["nosettle"] or float(np.max(np.abs(env.data.qvel[:5]))) < VR["qd"] or float(env.data.time) > VR["T"] + 2.0)
            if VR["dag"]:  # 학생이 움직이고 선생 행동은 기록만 (넘겨주기: 선생 조건, 또는 시간 초과)
                if _done or float(env.data.time) >= VR["T"] + VR["th"]:
                    VR["ph"] = 1; VR["t"] = float(env.data.time); a_teach = None
            else:
                if _done:
                    VR["ph"] = 1; VR["t"] = float(env.data.time); a_teach = None
                    act, _ = model.predict(obs_in, deterministic=not bool(os.environ.get("STOCH")))
                else:
                    act = a_teach.copy()
        if LP["on"] and a_teach is None and a_res is None and env.last_state is not None:
            _s_ = env.last_state; _both = bool(_s_.fixed_contact and _s_.moving_contact)
            _o = obs["actor"]; _q5 = float(env.data.qpos[5]); _qd5 = float(env.data.qvel[5])
            _ez = float(env.kin.fk(env.data.qpos[:5].copy())[0][2])
            _dg = float(np.linalg.norm(_o[39:41])) * 0.20  # 관측 큐브-목표 거리
            _lf = float(_s_.cube_xyz[2] - env.floor_z - env.cube_half[2])
            _gc = float(np.linalg.norm(_o[34:36])) * 0.15  # 관측 큐브-턱 중점 거리
            _a = np.asarray(act if _sc <= 0 else model.predict(obs_in, deterministic=True)[0], dtype=np.float32).copy(); _mod = False  # 탐색 중이어도 선생 행동은 평균 행동에서 만든다
            _settled = abs(_qd5) < LP["qd"]
            _far = _dg > LP["near"]
            if os.environ.get("LP_P0") == "1" and _far and not _both and float(_o[47]) < -0.2 and 0.06 < _q5 < 0.45 and _ez < 0.030 and _gc < 0.025 and _lf < 0.003:
                # 쥐려고 닫는 중(아직 두 턱이 다 닿지 않음): 수평 이동을 줄이고, 올라가지 않으며, 각도 고정
                _a[:2] = LP["xy"] * _a[:2]; _a[2] = min(float(_a[2]), 0.0); _a[3] = 0.0; _a[4] = min(float(_a[4]), -0.9); _mod = True
            elif _both and _far:
                if (not os.environ.get("LP_NOP1")) and _ez < LP["z1"] + 0.004 and not _settled and _lf < 0.003:
                    _a[:4] = 0.0; _a[4] = -1.0; _mod = True  # 턱이 아직 닫히는 중: 제자리
                elif _settled and _q5 > LP["corner"] and _ez < 0.030 and _lf < 0.003:
                    _a[:4] = 0.0; _a[4] = 1.0; _mod = True; LPM["corner"] += 1  # 모서리로 쥠(턱이 넓게 멈춤): 다시 열기
                elif os.environ.get("LP_NOP2"):
                    pass
                elif os.environ.get("LP_P2B") and _ez < LP["z1"]:
                    # 먼저 들기 (명령 상한): 명령 높이가 z1+LP_P2B_M 아래면 올리고, 넘으면 명령은 그대로 두고 실제 높이가 따라오길 기다림
                    _a[:2] = LP["xy"] * _a[:2]; _a[3] = (float(_a[3]) if os.environ.get("LP_PITCH_BASE") else 0.0); _a[4] = min(float(_a[4]), -0.9); _mod = True
                    _a[2] = 1.0 if float(env.ee_cmd[2]) < LP["z1"] + float(os.environ["LP_P2B"]) else 0.0
                elif _ez < LP["z1"]:
                    _a[:2] = LP["xy"] * _a[:2]; _a[2] = (float(np.clip((LP["z1"] + float(os.environ.get("LP_ZCMD_M", "0.004")) - float(env.ee_cmd[2])) / float(np.atleast_1d(env.ee_delta_xyz)[-1]), 0.0, 1.0)) if os.environ.get("LP_ZCMD") else float(os.environ.get("LP_ZUP", "1.0"))); _a[3] = (float(_a[3]) if os.environ.get("LP_PITCH_BASE") else 0.0); _a[4] = min(float(_a[4]), -0.9); _mod = True  # 먼저 수직으로 들기
                elif os.environ.get("LP_BRAKE") and _ez < LP["z1"] + float(os.environ.get("LP_BRAKE_BAND", "0.015")) and float(env.ee_cmd[2]) > _ez + float(os.environ.get("LP_BRAKE_LEAD", "0.010")):
                    _zb = float(np.clip((_ez + float(os.environ.get("LP_BRAKE_LEAD", "0.010")) - float(env.ee_cmd[2])) / float(np.atleast_1d(env.ee_delta_xyz)[-1]), -1.0, 0.0))
                    if _zb < float(_a[2]): _a[2] = _zb; _mod = True  # 먼저 들기 직후: 앞서간 높이 명령을 실제 높이 근처로 되돌림
                elif _dg > LP["cf"] and _ez < LP["zc"]:
                    _zc = float(np.clip((LP["zc"] - _ez) / float(np.atleast_1d(env.ee_delta_xyz)[-1]), 0.0, 1.0))
                    if _zc > float(_a[2]): _a[2] = _zc; _mod = True  # 높게 운반
            elif _both and os.environ.get("LP_PLACE") == "1":
                # 놓기: 관측 큐브-목표 오차로 중심 맞추기 -> 맞으면 수직 하강 -> 바닥에 닿고 맞으면 제자리에서 열기
                _e = -_o[39:41] * 0.20; _en = float(np.linalg.norm(_e)); _kp = float(os.environ.get("LP_KP", "0.5"))
                _a[:2] = np.clip(-_e / float(np.atleast_1d(env.ee_delta_xyz)[0]) * _kp, -1.0, 1.0); _a[4] = -1.0
                if _lf < float(os.environ.get("LP_FLOOR", "0.0015")):
                    if _en <= float(os.environ.get("LP_REL_TOL", "0.005")):
                        _a[:4] = 0.0; _a[4] = 1.0
                    else:
                        _a[2] = 0.5
                else:
                    _a[2] = float(os.environ.get("LP_DESC", "-0.6")) if _en <= float(os.environ.get("LP_DESC_TOL", "0.0035")) else 0.0
                _mod = True
            elif (not _both) and (not _far) and os.environ.get("LP_PLACE") == "1" and _lf < 0.0015 and 0.08 < _q5 < 0.45 and float(_o[47]) > 0.3 and _qd5 > 0.05 and _ez < 0.06:
                _a[:] = 0.0; _a[2] = 1.0; _a[4] = 1.0; _mod = True  # 연 직후: 똑바로 올라가기
            elif _both and LP["zn"] > 0:
                _zn = float(np.clip((LP["zn"] - _ez) / float(np.atleast_1d(env.ee_delta_xyz)[-1]), -1.0, 1.0))
                if _zn < float(_a[2]): _a[2] = _zn; _mod = True  # 목표 근처에서 높이 다시 들지 않음
            if os.environ.get("LP_DEBUG2") and not _far:
                _e2 = -_o[39:41] * 0.20; _tr = (_s_.cube_xyz[:2] - g)
                print(f"t{float(env.data.time):5.2f} both{int(_both)} q5 {_q5:.3f} ez {_ez*1000:5.1f} cmdz {env.ee_cmd[2]*1000:5.1f} lf {_lf*1000:5.1f} e_obs {np.round(_e2*1000,1)} e_true {np.round(_tr*1000,1)} base {np.round(np.asarray(act),2)} -> {np.round(_a,2)} mod{int(_mod)}", flush=True)
            if _mod:
                act = _a; a_teach = _a; LP["n"] += 1
        if REC is not None: RACT.append(np.asarray(a_teach if a_teach is not None else act, dtype=np.float32).copy()); RPH.append(0 if a_teach is not None else 1)
        _jaw_prev = float(env.data.qpos[5])
        if os.environ.get("LP_DEBUG") and env.last_state is not None and (env.last_state.fixed_contact or env.last_state.moving_contact or 0.0 < _jaw_prev < 0.45) and a_res is None and float(env.data.time) < (LPM["t_c"] or 99) + 2.0:
            _s0 = env.last_state; _e0 = env.kin.fk(env.data.qpos[:5].copy())[0]
            print(f"t{float(env.data.time):5.2f} fc{int(_s0.fixed_contact)}{int(_s0.moving_contact)} q5 {_jaw_prev:.3f} qd5 {float(env.data.qvel[5]):+.2f} ez {_e0[2]*1000:5.1f} cmdz {env.ee_cmd[2]*1000:5.1f} lift {(_s0.cube_xyz[2]-env.floor_z-env.cube_half[2])*1000:5.1f} cube {(_s0.cube_xyz[:2]-cube0)*1000} ee-c {(_e0[:2]-_s0.cube_xyz[:2])*1000} a {np.round(act,2)} T{int(a_teach is not None)}", flush=True)
        if os.environ.get("LP_DEBUG3") and env.last_state is not None and a_res is None and float(np.linalg.norm(env.last_state.cube_xyz[:2] - g)) < 0.05:
            _s3 = env.last_state; _e3 = env.kin.fk(env.data.qpos[:5].copy())[0]
            print(f"t{float(env.data.time):5.2f} both{int(_s3.fixed_contact and _s3.moving_contact)} q5 {float(env.data.qpos[5]):.3f} ez {_e3[2]*1000:5.1f} cmdz {env.ee_cmd[2]*1000:5.1f} lift {(_s3.cube_xyz[2]-env.floor_z-env.cube_half[2])*1000:5.1f} e_true {np.round((_s3.cube_xyz[:2]-g)*1000,1)} e_obs {np.round(-obs['actor'][39:41]*200,1)} act {np.round(np.asarray(act),2)}", flush=True)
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
        # 12-19: 쓸기 진단. 첫 닫기 전, 턱이 열린 동안 큐브 근처에서 낮은 높이의 어긋남·옆 속도·패드가 큐브 위에 낮게 온 걸음 수
        if APPR["t_close"] is None and t_lift is None and jaw > 0.45:
            _pf, _pm, _gmw, _ = env.kin.jaw_pads(env.data.qpos.copy())
            _ezw = float(env.kin.fk(env.data.qpos[:5].copy())[0][2])
            _en = float(np.linalg.norm(s.cube_xyz[:2] - _gmw[:2]))
            if _en < 0.06 and _ezw < 0.045:
                SWD["emax"] = max(SWD["emax"], _en)
                if SWD["gp"] is not None and _en < 0.045:
                    SWD["vmax"] = max(SWD["vmax"], float(np.linalg.norm(_gmw[:2] - SWD["gp"])) / max(t - SWD["tp"], 1e-3))
            for _p in (_pf, _pm):
                if float(np.linalg.norm(_p[:2] - s.cube_xyz[:2])) < 0.0177 and float(_p[2] - env.floor_z) < 0.037:
                    SWD["over"] += 1; SWD["over_zmin"] = min(SWD["over_zmin"], float(_p[2] - env.floor_z)); break
            SWD["gp"], SWD["tp"] = _gmw[:2].copy(), t
            SWD["push"] = float(np.linalg.norm(s.cube_xyz[:2] - cube0))
        sim_succ = sim_succ or env._post_until is not None
        if a_res is None and jaw < 0.35 and was_holding:
            _dl = R.T @ (s.cube_xyz[:2] - g)
            _on = float(s.cube_xyz[2] - env.floor_z - env.cube_half[2]) < 0.003
            if _on and float(np.max(np.abs(_dl))) <= 0.008:
                INH["n"] += 1
                if INH["t0"] is None: INH["t0"] = t
            if _on and float(np.max(np.abs(obs["actor"][39:41]))) * 0.2 <= 0.008: INH["n_obs"] += 1
        lift = float(s.cube_xyz[2] - env.floor_z - env.cube_half[2])
        if a_res is None and s.fixed_contact and s.moving_contact:
            if LPM["c0"] is None and lift < 0.002:
                LPM["c0"] = s.cube_xyz[:2].copy(); LPM["t_c"] = t
            if LPM["c0"] is not None and LPM["drag"] is None and lift > 0.005:
                LPM["drag"] = float(np.linalg.norm(s.cube_xyz[:2] - LPM["c0"])); LPM["jaw_l"] = jaw
            if LPM["t_c"] is not None and LPM["t_c2l"] is None and lift > 0.010: LPM["t_c2l"] = t - LPM["t_c"]
            _ez2 = float(env.kin.fk(env.data.qpos[:5].copy())[0][2]); _dg2 = float(np.linalg.norm(s.cube_xyz[:2] - g))
            if lift > 0.005 and _dg2 > 0.06: LPM["carry_z"].append(_ez2)
            if _dg2 < 0.05 and LPM["drag"] is not None: LPM["near_zmax"] = max(LPM["near_zmax"], _ez2)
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
        np.savez_compressed(os.path.join(os.environ["REC_DIR"], f"ep_{sd}" + (f"_{os.environ['NOISE_SEED']}" if os.environ.get("NOISE_SEED") else "") + ".npz"), obs=np.array(REC, dtype=np.float32), act=np.array(RACT, dtype=np.float32), ph=np.array(RPH, dtype=np.int8), hf=np.array(RHF, dtype=np.int8),
                            meta=np.array([sd, float(bool(a_res)), (stop or {}).get("margin", np.nan)], dtype=np.float64))
    if a_res: kind = "ok"
    elif a_res is not None: kind = "place_out"  # 중심은 목표 안인데 밑면이 넘침 (또는 로봇 접촉)
    elif t_grasp is None: kind = "no_grasp"
    elif t_lift is None: kind = "no_lift"
    else: kind = "carry_or_place"
    return {"seed": sd, "ns": os.environ.get("NOISE_SEED"), "hs_n": HS["n"], "pt": (None if pt is None else [pt[0], pt[1]]), "cube0": [float(cube0[0] * 1000), float(cube0[1] * 1000)],
            "A": bool(a_res), "kind": kind, "t_grasp": t_grasp, "t_lift": t_lift, "t_stop": t_stop, "n_grasp": n_regrasp,
            "stall": st_cnt, "vr_t": VR["t"], "lp_n": LP["n"], "lpm": {"drag": None if LPM["drag"] is None else round(LPM["drag"] * 1000, 1), "t_c2l": LPM["t_c2l"], "carry_z": (round(float(np.median(LPM["carry_z"])) * 1000, 1) if LPM["carry_z"] else None), "near_zmax": round(LPM["near_zmax"] * 1000, 1), "jaw_l": LPM["jaw_l"], "corner": LPM["corner"]}, "appr": APPR, "sw": {k: (round(v * 1000, 1) if isinstance(v, float) and k != "over" else v) for k, v in SWD.items() if k not in ("gp", "tp")}, "inh": INH, "rel": REL, "liftrec": LIFT_REC, "stop": stop, "end": end, "B": fp_ok(), "sim": bool(sim_succ)}


if __name__ == "__main__":
    mp, out = sys.argv[2], sys.argv[3]; s0, n = int(sys.argv[4]), int(sys.argv[5])
    pts = [tuple(map(float, p.split(","))) for p in os.environ["MAP_PTS"].split(";")] if os.environ.get("MAP_PTS") else [None]
    jobs = []
    for i, pt in enumerate(pts):
        for k in range(n):
            jobs.append((mp, s0 + i * 1000 + k, pt))
    if os.environ.get("JOBS"):  # 12-20 새벽: "sd:x,y;sd:-" 목록만 다시 돌림 (-는 env 기본 뽑기)
        jobs = [(mp, int(j.split(":")[0]), None if j.split(":")[1] == "-" else tuple(map(float, j.split(":")[1].split(","))),
                 int(j.split(":")[2]) if len(j.split(":")) > 2 else None) for j in os.environ["JOBS"].split(";")]
    with Pool(int(os.environ.get("EVAL_POOL", "8"))) as p:
        res = p.map(run, jobs, chunksize=1)
    with open(out, "a") as f:
        for r in res:
            r["tag"] = os.environ.get("MAP_TAG", "")
            f.write(json.dumps(r) + "\n")
    ok = sum(r["A"] for r in res)
    print(f"MAP {os.environ.get('MAP_TAG','')} A {ok}/{len(res)}", flush=True)
