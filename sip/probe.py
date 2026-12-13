"""Probe the verified SIP release in a fresh Python 3.11 process, without training."""
import hashlib
import math
from pathlib import Path
import sys
import tempfile
from types import ModuleType
import zipfile

import mujoco
import numpy as np
from PyInstaller.archive.readers import CArchiveReader

ZIP_HASH = "642dacadf2d3ceba2dd546c5cc30354ffb9a12252dceeaa96f39300c56658492"
EXE_HASH = "a0087fbfd4954ff5e4dffe4f5dd8c246ed50b4c6223623d9f119ee8fb14d5322"
EXE = "SingleInvertedPendulumSwingUp.exe"
ROOT = Path(__file__).resolve().parent


def load_release(folder):
    package = ROOT.parent / "runs" / "SIP.SwingUp.zip"
    with package.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != ZIP_HASH:
            raise ValueError("Unexpected SIP release")
    with zipfile.ZipFile(package) as archive:
        raw = archive.read(EXE)
    if hashlib.sha256(raw).hexdigest() != EXE_HASH:
        raise ValueError("Unexpected executable")
    exe = folder / EXE
    exe.write_bytes(raw)
    archive = CArchiveReader(str(exe))
    assets = folder / "assets"
    assets.mkdir()
    (assets / "inverted_pendulum.xml").write_bytes(
        archive.extract(r"pendulum_app\assets\inverted_pendulum.xml"))
    packed = archive.open_embedded_archive("PYZ.pyz")
    for name in ("reward_function", "pendulum_app", "pendulum_app.single_balance_reward",
                 "pendulum_app.double_swingup_reward", "pendulum_app.environment",
                 "pendulum_app.checker_score", "pendulum_app.storage", "pendulum_app.worker"):
        module = ModuleType(name)
        module.__package__ = name.rpartition(".")[0]
        module.__file__ = str(folder / (name + ".py"))
        if name == "pendulum_app":
            module.__package__ = name
            module.__path__ = [str(folder)]
        sys.modules[name] = module
        exec(packed.extract(name), module.__dict__)
    return sys.modules["pendulum_app.environment"], sys.modules["pendulum_app.checker_score"]


def probe(environment, checker):
    env = environment.Pendulum()
    worker = sys.modules["pendulum_app.worker"]
    callbacks = {name: worker.load_reward(ROOT / f"reward_{name}.py", "single")
                 for name in ("R", "G", "H", "E")}
    env.reset(seed=0)
    column = np.zeros(2)
    mujoco.mj_mulM(env.model, env.data, column, np.array([0., 1.]))
    print("hinge inertia", column[1], "pole mass", env.model.body("pole").mass[0])
    print("R G H E")
    for angle, speed in [(-math.pi, 0.), (-math.pi, 9.6), (0., 9.6), (0., 0.)]:
        values = [worker.reward_value(fn, [0., angle, 0., speed], [0.], env)
                  for fn in callbacks.values()]
        print(angle, speed, np.round(values, 5))
    print("MuJoCo", mujoco.__version__, "dt", env.dt, "limit", env.action_limit)
    print("offsets", environment.EVALUATION_ANGLE_OFFSETS_DEGREES)
    print("train reset 0", env.reset(seed=0))
    print("action offset steps GUI checker lecture hits max_abs_x")
    for action in (0., 3., -3.):
        for index, offset in enumerate(environment.EVALUATION_ANGLE_OFFSETS_DEGREES):
            start = environment.reset_evaluation_episode(env, index)
            np.testing.assert_allclose(start, [0, environment.wrap_angle(
                -math.pi + math.radians(offset)), 0, 0], atol=1e-12)
            gui = score = lecture = peak = 0.
            hits = 0
            for step in range(1, 1001):
                state, terminated, truncated = env.step([action])
                x, theta, _, _ = state
                peak = max(peak, abs(x))
                hit = int(abs(theta) < math.pi / 18)
                hits += hit
                gui += env.benchmark_reward(terminated)
                if not terminated:
                    np.testing.assert_allclose(callbacks["G"](*state, action),
                                               env.benchmark_reward(False), atol=1e-12, rtol=0)
                score += checker.checker_step_score(state, [action], "single", checker.ScoreParameters())
                lecture += hit - .2*x*x - .05*action*action
                if terminated or truncated:
                    break
            print(action, offset, step, *(round(v, 5) for v in (gui, score, lecture)), hits, round(peak, 5))


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        probe(*load_release(Path(tmp)))
