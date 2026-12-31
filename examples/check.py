"""End-to-end test on synthetic data. No robot or dataset access."""
import argparse
from pathlib import Path
import subprocess
import sys
import tempfile
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def run(script, *args):
    subprocess.run([sys.executable, str(ROOT / script), *args], check=True)


def read(path):
    with np.load(path, allow_pickle=False) as data:
        arrays = dict(data)
    assert all(np.isfinite(v).all() for v in arrays.values())
    n = len(arrays["size"])
    assert 1 <= n <= 16 and np.all(arrays["size"] > 0)
    if "poses" in arrays:
        poses, scores = arrays["poses"], arrays["scores"]
        assert poses.shape == (len(scores), 4, 4) and 0 < len(scores) <= 2000
        assert np.all(np.diff(scores) <= 1e-10)
        assert np.allclose(poses[:, 3], [0, 0, 0, 1])
        rot = poses[:, :3, :3]
        assert np.allclose(rot @ rot.transpose(0, 2, 1), np.eye(3), atol=1e-5)
        assert np.allclose(np.linalg.det(rot), 1, atol=1e-5)
    return arrays


def check(out, cuda):
    run("examples/make_cloud.py", out)
    for gripper in ["franka", "2f85"]:
        outputs = {}
        for backend in ["reference", "cpu"] + (["cuda"] if cuda else []):
            file = out / f"{gripper}-{backend}.npz"
            run("graspprog/run.py", out / "whole_m.npy", file, "--gripper", gripper, "--backend", backend)
            outputs[backend] = read(file)
        for key, value in outputs["reference"].items():
            np.testing.assert_array_equal(value.astype("f"), outputs["cpu"][key].astype("f"), err_msg=key)
        view = out / f"{gripper}-view.npz"
        run("graspprog/run.py", out / "view_m.npy", view, "--gripper", gripper,
            "--camera", "0.22", "0.18", "0.55")
        read(view)
    for task, cloud in [("complete", "whole_unit.npy"), ("partial", "view_unit.npy")]:
        file = out / f"{task}.npz"
        run("superqprog/run.py", task, out / cloud, file)
        read(file)
    print("Synthetic grasp and shape checks passed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cuda", action="store_true", help="also run the two CUDA grasp backends")
    with tempfile.TemporaryDirectory() as directory:
        check(Path(directory), parser.parse_args().cuda)
