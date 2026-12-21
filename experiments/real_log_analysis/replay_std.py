import sys, csv, numpy as np
kit = sys.argv[1]; sys.path.insert(0, kit)
import jetson_runner as jr
ctrl = jr.PolicyController(jr.Path(kit))
rms = ctrl.real_minus_sim
rows = [r for r in csv.DictReader(open(sys.argv[2])) if r['phase'] == 'policy']
t0 = float(rows[0]['t_s'])
Q = np.array([[float(r[f'q{j}']) for j in range(6)] for r in rows]) - rms
C = np.array([[float(r[f'cmd{j}']) for j in range(6)] for r in rows]) - rms
E = np.array([[float(r['ee_x_mm']), float(r['ee_y_mm'])] for r in rows]) / 1000
# edge rotation: logged ee (policy frame) vs FK of logged q
fk0 = np.array([ctrl.kin.fk(q[:5])[0][:2] for q in Q[:40]])
a = np.median(np.arctan2(E[:40,1]-jr.PAN_AXIS_XY[1], E[:40,0]-jr.PAN_AXIS_XY[0]) - np.arctan2(fk0[:,1]-jr.PAN_AXIS_XY[1], fk0[:,0]-jr.PAN_AXIS_XY[0]))
print('edge rot (rad) est', round(float(a), 4))
Q[:, 0] += a; C[:, 0] += a
ctrl.reset_state(Q[0])
ctrl.stall_explore_s = 0.0
lo, hi = float(sys.argv[3]), float(sys.argv[4])
prevq = Q[0]; prevt = 0.0
for i, r in enumerate(rows):
    t = float(r['t_s']) - t0; q = Q[i]
    dt = max(t - prevt, 1e-3); qd = (q - prevq) / dt if i else np.zeros(6); prevq, prevt = q, t
    cube = np.array([float(r['cube_x_mm']), float(r['cube_y_mm'])]) / 1000
    obs = ctrl.build_obs(q, qd, cube)
    # mean & std
    x = np.asarray(obs, np.float32); h = x
    for k, (W, b) in enumerate(ctrl.policy.layers):
        if k == len(ctrl.policy.layers) - 1: h = x
        x = x @ W.T + b
        if k < len(ctrl.policy.layers) - 1: x = np.maximum(0, x) if ctrl.policy.act != 'tanh' else np.tanh(x)
    ls = np.clip(h @ ctrl.policy.log_std[0].T + ctrl.policy.log_std[1], -20, 2)
    q_cmd, act = ctrl.step(q, qd, cube)
    if lo <= t <= hi and i % 2 == 0:
        print(f"t={t:5.2f} mean {np.round(np.tanh(x),2)} std {np.round(np.exp(ls),2)} | replay cmd-q {np.round(q_cmd-q,3)[:4]} log cmd-q {np.round(C[i]-q,3)[:4]}")
