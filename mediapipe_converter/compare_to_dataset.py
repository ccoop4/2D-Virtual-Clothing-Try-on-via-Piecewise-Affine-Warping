"""Measure six joint errors and arm overlap using held-out VITON labels."""
import argparse
import csv
import json
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

from convert import Converter

JOINTS = {"right_shoulder": 2, "left_shoulder": 5, "right_elbow": 3, "left_elbow": 6,
          "right_hip": 9, "left_hip": 12}


def read(root, name):
    meta = json.loads((root / "openpose_json" / f"{name}_keypoints.json").read_text())
    points = np.array(meta["people"][0]["pose_keypoints_2d"]).reshape(25, 3)
    mask = np.asarray(Image.open(root / "image-parse-v3" / f"{name}.png"))
    return points, np.isin(mask, [14, 15])


def compare(root, names, out):
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as folder, Converter() as converter, out.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["person", *JOINTS, "arm_iou"])
        for name in names:
            with Image.open(root / "image" / f"{name}.jpg") as image:
                converter.convert(image, folder, name)
            ref, a = read(root, name)
            pred, b = read(Path(folder), name)
            errors = np.linalg.norm(ref[:, :2] - pred[:, :2], axis=1)
            writer.writerow([name, *[round(errors[i], 2) if ref[i, 2] > 0 else "" for i in JOINTS.values()],
                             round((a & b).sum() / max(1, (a | b).sum()), 4)])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("data/viton/test"))
    parser.add_argument("--names", nargs="+", default=["00013_00", "02460_00", "00017_00", "00055_00", "00067_00"])
    parser.add_argument("--out", type=Path, default=Path("results/pose.csv"))
    compare(**vars(parser.parse_args()))
