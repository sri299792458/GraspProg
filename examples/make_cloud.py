"""Make small synthetic inputs, in metres for grasping and normalized for fitting."""
from pathlib import Path
import argparse
import numpy as np


def surface_points(radii, count):
    """Fibonacci directions give even coverage of the underlying sphere."""
    i = np.arange(count) + 0.5
    y = 2 * i / count - 1
    angle = i * np.pi * (3 - np.sqrt(5))
    ring = np.sqrt(1 - y * y)
    return radii * np.column_stack([ring * np.cos(angle), y, ring * np.sin(angle)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?", default=Path("outputs"))
    out = parser.parse_args().directory
    out.mkdir(exist_ok=True, parents=True)
    rng = np.random.default_rng(123)
    # A convex ellipsoid. Select the surface facing a pinhole camera by testing
    # the outward normal against the ray to the camera. No simulated sensor noise.
    radii = np.array([0.026, 0.062, 0.032])
    camera = np.array([0.22, 0.18, 0.55])
    whole = surface_points(radii, 4096)
    surface = surface_points(radii, 10000)
    visible = np.sum(surface / radii**2 * (camera - surface), axis=1) > 0
    view = rng.choice(surface[visible], 4096, replace=False)
    view_centered = view - view.mean(0)
    np.save(out / "whole_m.npy", whole)
    np.save(out / "view_m.npy", view)
    np.save(out / "whole_unit.npy", whole / (2 * radii.max()))
    np.save(out / "view_unit.npy", view_centered / (2 * np.abs(view_centered).max()))
    print(f"Wrote four synthetic clouds to {out}")


if __name__ == "__main__":
    main()
