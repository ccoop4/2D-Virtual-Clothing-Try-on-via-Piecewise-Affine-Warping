"""Compare same-ID garment colors on a common, fully covered interior."""
import csv
from pathlib import Path

import cv2
import numpy as np

from tryon.baseline import global_affine
from tryon.candidates import compute_stats, group_members
from tryon.data import UPPER_CLOTHES, load_garment, load_person
from tryon.pipeline import try_on


def main():
    root = Path("data/viton/test")
    stats = compute_stats(root)
    with Path("evaluation/reconstruction.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["person", "sleeve", "common_fraction", "global_mae", "piecewise_mae", "adaptive_mae"])
        for path in sorted(Path("data/annotations").glob("*.json")):
            name = path.stem
            shirt = load_garment(root, name)
            if name not in group_members(stats, shirt.sleeve):
                continue
            person = load_person(root, name)
            single, alpha = global_affine(person, shirt)
            mesh = try_on(person, shirt, fit_outline=False)
            adaptive = try_on(person, shirt)
            target = person.parse == UPPER_CLOTHES
            common = target & (alpha > .99) & (mesh.alpha > .99) & (adaptive.alpha > .99)
            if not common.any():
                raise ValueError(f"No shared foreground for {name}")
            errors = [cv2.absdiff(person.image, image)[common].mean()
                      for image in (single, mesh.output, adaptive.output)]
            writer.writerow([name, shirt.sleeve, round(common.sum()/target.sum(), 5),
                             *[round(x, 4) for x in errors]])


if __name__ == "__main__":
    main()
