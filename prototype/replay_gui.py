"""Open an isolated original DIP GUI for a trusted local actor."""
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import torch
from evaluate_dip import load_actor, verified_archive


def install(folder, model):
    targets = list(folder.glob("InvertedPendulum-*/latest.pt"))
    if len(targets) != 1:
        raise ValueError("Expected one saved session. Wait for View to be enabled.")
    target = targets[0]
    if torch.load(target, map_location="cpu", weights_only=True)["step"] != 1:
        raise ValueError("Refusing to replace a checkpoint other than step 1.")
    shutil.copyfile(target, folder / "bootstrap.pt")
    staged = folder / "selected.pt"
    staged.write_bytes(model)
    os.replace(staged, target)
    if target.read_bytes() != model:
        raise IOError("Checkpoint verification failed")


def main():
    source = Path(sys.argv[1])
    original = Path("runs/original/DoubleInvertedPendulum.exe")
    verified_archive(original)
    import io
    model = source.read_bytes()
    load_actor(io.BytesIO(model))
    print(source, hashlib.sha256(model).hexdigest())
    with tempfile.TemporaryDirectory(prefix="dip-") as tmp:
        folder = Path(tmp)
        exe = folder / original.name
        shutil.copyfile(original, exe)
        shutil.copyfile(Path(__file__).with_name("reward_baseline.py"), folder / "reward_function.py")
        env = dict(os.environ, TEMP=tmp, TMP=tmp, TMPDIR=tmp)
        with subprocess.Popen([str(exe)], cwd=folder, env=env) as gui:
            print("In this NEW GUI set Max steps = 1 and click Start once.")
            input("After training finishes and View is enabled, press Enter HERE: ")
            if gui.poll() is not None:
                return
            install(folder, model)
            print("READY. Click View. Do not click Start again. Close GUI to finish.", flush=True)


if __name__ == "__main__":
    main()
