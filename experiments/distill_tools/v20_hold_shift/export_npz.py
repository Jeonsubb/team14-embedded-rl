"""SB3 SAC zip -> Jetson actor_weights.npz (W0..W2, b0..b2, Wls, bls, num_layers, activation, squash). 사용: export_npz.py <zip> <out.npz> [ref.npz]"""
import sys, numpy as np
sys.path.insert(0, "/Users/jeondonghun/embeded/emb_tp_v4_realft")
from stable_baselines3 import SAC
a = SAC.load(sys.argv[1], device="cpu").actor
L = [a.latent_pi[0], a.latent_pi[2], a.mu]
z = {}
for i, l in enumerate(L):
    z[f"W{i}"] = l.weight.detach().numpy().astype(np.float32); z[f"b{i}"] = l.bias.detach().numpy().astype(np.float32)
z["Wls"] = a.log_std.weight.detach().numpy().astype(np.float32); z["bls"] = a.log_std.bias.detach().numpy().astype(np.float32)
if len(sys.argv) > 3:
    r = np.load(sys.argv[3], allow_pickle=False)
    for k in ("num_layers", "activation", "squash"): z[k] = r[k]
    for k in r.files:
        if k in z and k not in ("num_layers", "activation", "squash"):
            assert z[k].shape == r[k].shape, (k, z[k].shape, r[k].shape)
else:
    z["num_layers"] = np.array(3); z["activation"] = np.array("relu"); z["squash"] = np.array(1)
np.savez(sys.argv[2], **z); print("saved", sys.argv[2], {k: z[k].shape for k in z})
