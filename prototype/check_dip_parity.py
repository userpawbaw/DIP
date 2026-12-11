"""Compare the independent evaluator with modules from the verified course executable."""
import argparse
import json
import math
import sys
import tempfile
from pathlib import Path
from types import ModuleType

import numpy as np
import torch

from evaluate_dip import Environment, XML_MEMBER, load_actor, rollout, verified_archive


def reference_modules(archive, folder):
    packed = archive.open_embedded_archive("PYZ.pyz")
    modules = []
    for short_name in ("", "environment", "learning", "checker_score"):
        name = f"pendulum_app.{short_name}" if short_name else "pendulum_app"
        module = ModuleType(name)
        module.__package__ = "pendulum_app"
        module.__file__ = str(folder / f"{short_name or '__init__'}.py")
        if not short_name:
            module.__path__ = [str(folder)]
        sys.modules[name] = module
        exec(packed.extract(name), module.__dict__)
        modules.append(module)
    return modules[1:]


@torch.inference_mode()
def compare(archive, checkpoint, folder):
    xml = archive.extract(XML_MEMBER)
    assets = folder / "assets"
    assets.mkdir()
    (assets / "inverted_double_pendulum.xml").write_bytes(xml)
    environment, learning, checker = reference_modules(archive, folder)
    env, ref = Environment(xml.decode("utf-8")), environment.DoublePendulum()
    actor = load_actor(checkpoint)
    ref_actor = learning.SACPolicy(9, 1.0).eval()
    ref_actor.load_state_dict(actor.state_dict())
    score_parameters = checker.ScoreParameters()
    assert ref.dt == 0.05
    max_error = {"physics": 0., "observation": 0., "action": 0., "scores": 0.}

    def check(name, actual, expected):
        error = float(np.max(np.abs(np.asarray(actual) - np.asarray(expected))))
        max_error[name] = max(max_error[name], error)
        np.testing.assert_allclose(actual, expected, rtol=0., atol=1e-8, err_msg=name)

    threshold = math.pi / 18
    for angle, expected in ((np.nextafter(threshold, 0.), 1.), (threshold, 0.),
                            (np.nextafter(threshold, np.inf), 0.)):
        for lower, upper in ((angle, 0.), (0., -angle)):
            sample = [0., lower, upper, 0., 0., 0.]
            check("scores", checker.checker_step_score(sample, [0.], "double", score_parameters), expected)

    results = []
    for mode in ("fixed", "actor", "horizon"):
        for seed in (range(5) if mode != "horizon" else (0,)):
            state, reference_state = env.reset(seed), ref.reset(seed=seed)
            if mode == "horizon":
                env.steps = ref.steps = 999
            total = checker_total = 0.0
            for _ in range(1000):
                check("observation", state, reference_state)
                observation = env.policy_state()
                reference_obs = environment.policy_observation(ref, reference_state, 9)
                check("observation", observation, reference_obs)
                action = actor(torch.as_tensor(observation, dtype=torch.float32)).item()
                ref_action = ref_actor(torch.as_tensor(reference_obs, dtype=torch.float32)).item()
                check("action", action, ref_action)
                if mode == "fixed":
                    action = (1.5, -1.5, 0.15, -0.10)[env.steps % 4]
                state, terminated, truncated = env.step(action)
                reference_state, ref_terminated, ref_truncated = ref.step(np.array([action]))
                assert (terminated, truncated) == (ref_terminated, ref_truncated)
                for key in ("qpos", "qvel", "ctrl", "site_xpos", "qfrc_constraint", "time"):
                    check("physics", getattr(env.data, key), getattr(ref.data, key))
                check("observation", state, reference_state)
                benchmark = ref.benchmark_reward(ref_terminated)
                check("scores", env.gui_score(terminated), benchmark)
                x, a1, a2 = state[:3]
                applied = float(env.data.ctrl[0])
                expected = float(abs(a1) < math.pi/18 and abs(a2) < math.pi/18) - .1*x**2 - .05*applied**2
                reference_score = checker.checker_step_score(reference_state, [applied], "double", score_parameters)
                check("scores", expected, reference_score)
                checker_total += reference_score
                total += benchmark
                if terminated or truncated:
                    break
            results.append({"mode": mode, "seed": seed, "steps": env.steps,
                            "terminated": terminated, "truncated": truncated, "gui_benchmark": total})
            if mode == "actor":
                independent = rollout(env, actor, seed)
                check("scores", independent["gui_benchmark"], total)
                check("scores", independent["checker_default_score"], checker_total)
    return {"max_absolute_error": max_error, "cases": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("exe", type=Path)
    parser.add_argument("checkpoint", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as folder:
        report = compare(verified_archive(args.exe), args.checkpoint, Path(folder))
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
