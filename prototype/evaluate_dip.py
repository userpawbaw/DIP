"""Evaluate a trusted DIP v3 SAC checkpoint using the published Balancing build."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import mujoco
import numpy as np
import torch
from PyInstaller.archive.readers import CArchiveReader
from torch import nn


EXE_SHA256 = "c2895b26517acfddd7f28666b173ec4bf0f23ca628bea8a0d3e08e9d1521befe"
XML_MEMBER = r"pendulum_app\assets\inverted_double_pendulum.xml"
HORIZON = 1000
SUBSTEPS = 5


def verified_archive(exe):
    with exe.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != EXE_SHA256:
        raise ValueError(f"Unverified DIP executable SHA256: {actual}")
    return CArchiveReader(str(exe))


class Environment:
    def __init__(self, xml):
        self.model = mujoco.MjModel.from_xml_string(xml)
        self.data = mujoco.MjData(self.model)
        self.steps = 0

    def reset(self, seed):
        rng = np.random.default_rng(seed)
        mujoco.mj_resetData(self.model, self.data)
        self.steps = 0
        self.data.qpos[:] = self.model.qpos0 + rng.uniform(-0.1, 0.1, self.model.nq)
        self.data.qvel[:] = 0.1 * rng.standard_normal(self.model.nv)
        mujoco.mj_forward(self.model, self.data)
        return self.reward_state()

    def reward_state(self):
        x, lower, relative = self.data.qpos
        v, lower_rate, relative_rate = self.data.qvel
        angles = (np.array([lower, lower + relative]) + np.pi) % (2.0 * np.pi) - np.pi
        return np.array([x, *angles, v, lower_rate, lower_rate + relative_rate])

    def policy_state(self):
        angles = self.data.qpos[1:]
        return np.concatenate((self.data.qpos[:1], np.sin(angles), np.cos(angles),
                               np.clip(self.data.qvel, -10., 10.),
                               np.clip(self.data.qfrc_constraint[:1], -10., 10.)))

    def step(self, action):
        scalar = float(np.asarray(action).reshape(1)[0])
        if not math.isfinite(scalar):
            raise ValueError("The policy produced a non-finite action")
        self.data.ctrl[0] = np.clip(scalar, -1., 1.)
        mujoco.mj_step(self.model, self.data, nstep=SUBSTEPS)
        self.steps += 1
        state = self.reward_state()
        if not np.isfinite(state).all():
            raise ValueError("The simulation produced a non-finite state")
        mujoco.mj_rnePostConstraint(self.model, self.data)
        return state, bool(self.data.site_xpos[0, 2] <= 1.0), self.steps >= HORIZON

    def gui_score(self, terminated):
        tip_x, _, height = self.data.site_xpos[0]
        lower_rate, relative_rate = self.data.qvel[1:]
        distance = 0.01 * tip_x**2 + (height - 2.0)**2
        velocity = 0.001 * lower_rate**2 + 0.005 * relative_rate**2
        return float(10.0 * (not terminated) - distance - velocity)


class Actor(nn.Module):
    def __init__(self):
        super().__init__()
        self.input_layer = nn.Linear(9, 256)
        self.hidden_layers = nn.ModuleList([nn.Linear(256, 256)])
        self.mean_layer = nn.Linear(256, 1)
        self.log_std_layer = nn.Linear(256, 1)

    def forward(self, state):
        features = torch.relu(self.hidden_layers[0](torch.relu(self.input_layer(state))))
        return torch.tanh(self.mean_layer(features))


def load_actor(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    expected = {"format_version": 3, "state_dim": 9, "action_dim": 1, "environment": "double",
                "algorithm": "sac"}
    if (any(checkpoint.get(key) != value for key, value in expected.items())
            or tuple(checkpoint.get("hidden_dims", ())) != (256, 256)):
        raise ValueError("Expected a v3 Double Pendulum SAC 9→256→256→1 checkpoint")
    actor = Actor().eval()
    weights = checkpoint["actor"]
    if any(param.dtype != torch.float32 or not torch.isfinite(param).all() for param in weights.values()):
        raise ValueError("Expected finite float32 actor tensors")
    actor.load_state_dict(weights)
    return actor


@torch.inference_mode()
def rollout(env, actor, seed):
    env.reset(seed)
    initial = np.concatenate((env.data.qpos, env.data.qvel)).astype("<f8")
    initial_sha = hashlib.sha256(initial.tobytes()).hexdigest()
    hits = cart_squared = effort_squared = gui_return = 0.0
    for index in range(HORIZON):
        action = actor(torch.as_tensor(env.policy_state(), dtype=torch.float32)).item()
        state, terminated, truncated = env.step(action)
        x, angle1, angle2 = state[:3]
        hits += abs(angle1) < math.pi / 18 and abs(angle2) < math.pi / 18
        cart_squared += x**2
        effort_squared += action**2
        gui_return += env.gui_score(terminated)
        if terminated or truncated:
            break
    steps = index + 1
    return {"eval_seed": seed, "reset_sha256": initial_sha, "steps": steps,
            "completed": steps == HORIZON and not terminated, "terminated": terminated,
            "angle_hits": int(hits), "angle_fraction_horizon": float(hits / HORIZON),
            "rms_x": math.sqrt(cart_squared / steps), "rms_action": math.sqrt(effort_squared / steps),
            "lecture_score": float(hits - 0.2 * cart_squared - 0.05 * effort_squared),
            "checker_default_score": float(hits - 0.1 * cart_squared - 0.05 * effort_squared),
            "gui_benchmark": gui_return}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("exe", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--seeds", required=True, type=int, nargs="+")
    parser.add_argument("--csv", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    xml = verified_archive(args.exe).extract(XML_MEMBER).decode("utf-8")
    env, actor = Environment(xml), load_actor(args.checkpoint)
    with args.checkpoint.open("rb") as stream:
        checkpoint_sha = hashlib.file_digest(stream, "sha256").hexdigest()
    rows = [{"checkpoint_sha256": checkpoint_sha, **rollout(env, actor, seed)} for seed in args.seeds]
    if args.csv:
        with args.csv.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    print(json.dumps(rows, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
