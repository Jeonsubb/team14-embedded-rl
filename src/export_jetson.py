"""Export a trained SB3 Asymmetric SAC / PPO policy into a complete standalone Lab 410 Jetson Kit.

Copies the verified Lab 410 jetson_kit/ runtime template (arm_io_node.py, hardware_interface.py,
camera_io.py, check_jetson_env.py, check_zero_pose.py, test_camera_and_detector.py,
calibrate_arm_camera.py, calibrate_homography.py, jetson_runner.py, JETSON_GUIDE.md, vision_pose_best.pt),
injects the newly trained pure-NumPy 48D actor weights & latest config/kinematics/vision, and verifies
PyTorch vs NumPy numerical parity (< 1e-5) automatically!
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO, SAC

from .env import GRIP_HIGH_RAD, GRIP_LOW_RAD, ROOT


def extract_actor_weights(model, algo: str) -> dict[str, np.ndarray]:
    layers: list[tuple[np.ndarray, np.ndarray]] = []
    if algo == "sac":
        actor = model.policy.actor
        for m in actor.latent_pi.modules():
            if isinstance(m, torch.nn.Linear):
                layers.append((m.weight.detach().cpu().numpy().astype(np.float32), m.bias.detach().cpu().numpy().astype(np.float32)))
        layers.append((actor.mu.weight.detach().cpu().numpy().astype(np.float32), actor.mu.bias.detach().cpu().numpy().astype(np.float32)))
        activation = "relu"
        squash = 1
    else:
        for m in model.policy.mlp_extractor.policy_net.modules():
            if isinstance(m, torch.nn.Linear):
                layers.append((m.weight.detach().cpu().numpy().astype(np.float32), m.bias.detach().cpu().numpy().astype(np.float32)))
        layers.append((model.policy.action_net.weight.detach().cpu().numpy().astype(np.float32), model.policy.action_net.bias.detach().cpu().numpy().astype(np.float32)))
        activation = "tanh"
        squash = 0

    out: dict[str, np.ndarray] = {
        "num_layers": np.array(len(layers), dtype=np.int32),
        "activation": np.array(activation),
        "squash": np.array(squash, dtype=np.int32),
    }
    for i, (W, b) in enumerate(layers):
        out[f"W{i}"] = W
        out[f"b{i}"] = b
    return out


def numpy_forward(weights: dict[str, np.ndarray], obs: np.ndarray) -> np.ndarray:
    x = np.asarray(obs, dtype=np.float32)
    n = int(weights["num_layers"])
    act = str(weights["activation"])
    squash = bool(int(weights["squash"]))
    for i in range(n):
        x = x @ weights[f"W{i}"].T + weights[f"b{i}"]
        if i < n - 1:
            x = np.tanh(x) if act == "tanh" else np.maximum(0.0, x)
    if squash:
        x = np.tanh(x)
    return np.clip(x, -1.0, 1.0)


def export_model(model_path: Path, algo: str, action_mode: str, out_dir: Path) -> float:
    cls = SAC if algo == "sac" else PPO
    model = cls.load(model_path, device="cpu")
    weights = extract_actor_weights(model, algo)

    is_dict = hasattr(model.observation_space, "spaces")
    actor_dim = int(model.observation_space["actor"].shape[0] if is_dict else model.observation_space.shape[0])

    # Numerical verification: PyTorch Actor vs Pure-NumPy Actor across 32 random observations
    rng = np.random.default_rng(0)
    max_diff = 0.0
    for _ in range(32):
        a_obs = rng.uniform(-1.5, 1.5, size=(actor_dim,)).astype(np.float32)
        if is_dict:
            c_dim = int(model.observation_space["critic"].shape[0])
            obs_in = {"actor": a_obs, "critic": rng.uniform(-2.0, 2.0, size=(c_dim,)).astype(np.float32)}
        else:
            obs_in = a_obs
        pt_act, _ = model.predict(obs_in, deterministic=True)
        np_act = numpy_forward(weights, a_obs)
        max_diff = max(max_diff, float(np.max(np.abs(pt_act - np_act))))

    assert max_diff < 1.0e-5, f"Numerical mismatch too large: {max_diff}"

    out_dir = Path(out_dir)
    template_dir = ROOT / "jetson_kit"
    if template_dir.exists() and template_dir.resolve() != out_dir.resolve():
        if out_dir.exists():
            shutil.rmtree(out_dir)
        shutil.copytree(template_dir, out_dir, ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "homography.json", "trial_*", "dryrun_*"))
    else:
        (out_dir / "config").mkdir(parents=True, exist_ok=True)
        (out_dir / "models").mkdir(parents=True, exist_ok=True)
        (out_dir / "logs").mkdir(parents=True, exist_ok=True)

    # Save freshly trained 48D weights & sync latest repo config/kinematics/vision
    np.savez(out_dir / "models/actor_weights.npz", **weights)
    shutil.copyfile(ROOT / "config/control.yaml", out_dir / "config/control.yaml")
    shutil.copyfile(ROOT / "config/task.yaml", out_dir / "config/task.yaml")
    shutil.copyfile(ROOT / "src/kinematics.py", out_dir / "kinematics.py")
    shutil.copyfile(ROOT / "src/vision.py", out_dir / "vision.py")

    manifest = {
        "algo": algo,
        "asymmetric": is_dict,
        "action_mode": action_mode,
        "obs_dim": actor_dim,
        "act_dim": int(model.action_space.shape[0]),
        "grip_range_rad": [GRIP_LOW_RAD, GRIP_HIGH_RAD],
        "goal_center_m": [0.390, 0.000, -0.0048495945],
        "goal_half_width_m": [0.025, 0.025],
        "max_export_diff": max_diff,
        "source_model": str(model_path),
    }
    (out_dir / "models/manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return max_diff


def main() -> None:
    p = argparse.ArgumentParser(description="Export trained SB3 model to a complete Lab 410 Jetson Kit")
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--algo", choices=("sac", "ppo"), default="sac")
    p.add_argument("--action-mode", choices=("ee_delta", "joint_delta"), default="ee_delta")
    p.add_argument("--out-dir", type=Path, required=True)
    args = p.parse_args()
    diff = export_model(args.model, args.algo, args.action_mode, args.out_dir)
    print(f"Exported complete Lab 410 Jetson Kit: {args.model} -> {args.out_dir} | PyTorch vs NumPy max_diff = {diff:.3e}")


if __name__ == "__main__":
    main()
