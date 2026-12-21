"""12-11 저녁: 목표 관측 변환 선생을 정책 안으로 증류한다 (실행기 입력 조작 없이 같은 행동).
 선생 = 원래 정책(base)에 goal_tf.tf(obs, TF) 를 넣은 것, 학생 = base에서 시작해 원래 관측만 보고 같은 평균 행동/ log_std를 내도록 학습.
 상태 표본: npz 의 anchor_obs / noisy_obs (collect_place 형식) 또는 obs (eval_map REC_DIR 형식, 디렉터리면 안의 ep_*.npz 전부)
사용: distill_train.py <base.zip> <out.zip> <data...>   환경 변수: TF (예 "s=0.005,0"), STEPS(6000), LR(1e-4), BS(2048), INIT(학생 시작 모델, 기본 base)"""
import sys, os, glob, copy, numpy as np, torch
from stable_baselines3 import SAC
sys.path.insert(0, "/Users/jeondonghun/embeded/emb_tp_v4_realft"); sys.path.insert(0, "/tmp/pp_scripts")
import goal_tf
torch.set_num_threads(int(os.environ.get("TORCH_THREADS", "6")))
base, out = sys.argv[1], sys.argv[2]
TF = os.environ.get("TF", ""); STEPS = int(os.environ.get("STEPS", "6000")); LR = float(os.environ.get("LR", "1e-4")); BS = int(os.environ.get("BS", "2048"))
teacher = SAC.load(base, device="cpu").actor.eval()
model = SAC.load(os.environ.get("INIT", base), device="cpu"); actor = model.actor
for p in teacher.parameters(): p.requires_grad_(False)
X = []; AF = []; PH0 = []; HF = []
for a in sys.argv[3:]:
    files = sorted(glob.glob(os.path.join(a, "ep_*.npz"))) if os.path.isdir(a) else [a]
    for fn in files:
        d = np.load(fn)
        for k in ("obs", "anchor_obs", "noisy_obs"):
            if k in d.files:
                X.append(d[k][:, :48]); n = len(d[k])
                HF.append(d["hf"].astype(bool) if (k == "obs" and "hf" in d.files and len(d["hf"]) == n) else np.zeros(n, bool))
                if k == "obs" and "act" in d.files and "ph" in d.files and len(d["act"]) == n:
                    AF.append(d["act"][:, :5]); PH0.append(d["ph"] == 0)
                else:
                    AF.append(np.zeros((n, 5), np.float32)); PH0.append(np.zeros(n, bool))
X = np.concatenate(X).astype(np.float32); AF = np.concatenate(AF).astype(np.float32); PH0 = np.concatenate(PH0)
print(f"12-19 준비 자세 경유 선생 표본(기록 행동을 목표로 씀) {PH0.sum()} ({PH0.mean()*100:.1f}%)", flush=True)
XT = goal_tf.tf(X, TF) if TF else X.copy()
HF = np.concatenate(HF)
if os.environ.get("HS_R"):  # 12-20 fold10: 쥔 표본(hf=1)만 선생 관측의 큐브를 팔 바깥쪽으로 HS_R(m) 옮김 (실행기 --hold-shift-mm와 같은 변환)
    XT = goal_tf.radial_shift(XT, HF, float(os.environ["HS_R"])); print(f"쥔 표본 {HF.sum()} ({HF.mean()*100:.1f}%), 보정 {float(os.environ['HS_R'])*1000:.1f} mm", flush=True)
chg = np.abs(XT - X).max(1) > 1e-6
print(f"표본 {len(X)}, 변환으로 관측이 바뀐 표본 {chg.mean()*100:.1f}%", flush=True)
X = torch.as_tensor(X); XT = torch.as_tensor(XT)
Z = torch.zeros(1, 62)
def D(x): return {"actor": x, "critic": Z.expand(len(x), 62)}
with torch.no_grad():
    mu_t, ls_t = [], []
    for i in range(0, len(X), 65536):
        m, l, _ = teacher.get_action_dist_params(D(XT[i:i + 65536])); mu_t.append(torch.tanh(m)); ls_t.append(l)
    mu_t = torch.cat(mu_t); ls_t = torch.cat(ls_t)
    if os.environ.get("EXPERT") in ("2", "3", "4", "5", "6", "7", "8"):  # 12-11 밤: 오른쪽 가장자리 접근 잔차 보정 (+3 회복) (원래 관측 기준)
        import edge_expert
        A2, m2 = (edge_expert.apply_batch4(X.numpy(), mu_t.numpy()) if os.environ.get("EXPERT") == "4" else edge_expert.apply_batch5(X.numpy(), mu_t.numpy()) if os.environ.get("EXPERT") == "5" else edge_expert.apply_batch6(X.numpy(), mu_t.numpy()) if os.environ.get("EXPERT") == "6" else edge_expert.apply_batch7(X.numpy(), mu_t.numpy()) if os.environ.get("EXPERT") == "7" else (edge_expert.apply_batch8b if os.environ.get("EX_H8V", "2") == "2" else edge_expert.apply_batch8)(X.numpy(), mu_t.numpy()) if os.environ.get("EXPERT") == "8" else edge_expert.apply_batch(X.numpy() if torch.is_tensor(X) else X, mu_t.numpy(), "3" if os.environ.get("EXPERT") == "3" else "2"))
        print(f"잔차 보정 적용 표본 {m2.sum()} ({m2.mean()*100:.2f}%), 평균 |보정| {np.abs(A2[m2] - mu_t.numpy()[m2]).mean(0).round(3) if m2.any() else 0}", flush=True)
        mu_t = torch.as_tensor(A2, dtype=torch.float32); chg = chg | m2
    if PH0.any():
        _af = torch.as_tensor(np.clip(AF[PH0], -float(os.environ.get("VR_ACLIP", "0.995")), float(os.environ.get("VR_ACLIP", "0.995"))))
        _lam = float(os.environ.get("VR_LAMBDA", "1.0"))  # 12-20 새벽 자기 모방: 기록 행동 쪽으로 이 비율만큼만 옮김 (잡음 축소)
        mu_t[torch.as_tensor(PH0)] = mu_t[torch.as_tensor(PH0)] + _lam * (_af - mu_t[torch.as_tensor(PH0)])
        chg = chg | PH0
    m0, _, _ = teacher.get_action_dist_params(D(X[:65536]))
    print("선생과 원래 정책 차이 (tanh RMS, 축별, 바뀐 표본):", np.round(torch.sqrt(((torch.tanh(m0) - mu_t[:65536])[torch.as_tensor(chg[:65536])] ** 2).mean(0)).numpy(), 3), flush=True)
W = torch.as_tensor(np.where(chg, 1.0, float(os.environ.get("W_SAME", "1.0"))), dtype=torch.float32)
opt = torch.optim.Adam(actor.parameters(), lr=LR); actor.train()
g = torch.Generator().manual_seed(int(os.environ.get("SEED", "0"))); torch.manual_seed(int(os.environ.get("SEED", "0")))
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, STEPS)
for it in range(STEPS + 1):
    i = torch.randint(0, len(X), (BS,), generator=g)
    mu, ls, _ = actor.get_action_dist_params(D(X[i]))
    l_mu = ((((torch.tanh(mu) - mu_t[i]) ** 2).mean(1)) * W[i]).mean()
    l_ls = ((ls - ls_t[i]) ** 2).mean()
    loss = l_mu + 0.1 * l_ls
    opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    if it % 1000 == 0:
        print(f"it {it} 평균행동 {l_mu.item():.6f} log_std {l_ls.item():.5f}", flush=True)
actor.eval()
with torch.no_grad():
    res = []
    for i in range(0, len(X), 65536):
        m, _, _ = actor.get_action_dist_params(D(X[i:i + 65536])); res.append(((torch.tanh(m) - mu_t[i:i + 65536]) ** 2).mean(1))
    res = torch.cat(res).sqrt().numpy()
print(f"학습 뒤 잔차 RMS: 바뀐 표본 {np.sqrt((res[chg]**2).mean()):.4f} (90% {np.quantile(res[chg],0.9):.4f}), 그대로 표본 {np.sqrt((res[~chg]**2).mean()) if (~chg).any() else 0:.4f}", flush=True)
model.save(out); print("저장", out, flush=True)
