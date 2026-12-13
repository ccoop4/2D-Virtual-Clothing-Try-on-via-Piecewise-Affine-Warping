"""Deterministic matched-sleeve comparisons, cycling through annotated garments."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from tryon.baseline import global_affine
from tryon.candidates import compute_stats, group_members
from tryon.composite import OCCLUDERS
from tryon.data import UPPER_CLOTHES, load_garment, load_person
from tryon.pipeline import try_on
from tryon.sleeves import require_match

VARIANTS = {
    "global": None, "piecewise": {"fit_outline": False}, "adaptive": {},
    "no_neck_cut": {"neck_cut": False}, "no_trim": {"trim": False},
    "no_occlusion": {"occlusion": False}, "no_feather": {"sigma": 0},
    "edge_fill": {"cleanup": True},
}


def evaluate(root, annotations, count, out, mediapipe=False):
    stats = compute_stats(root)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["group", "person", "shirt", "method", "iou", "uncovered", "occluded_pixels", "fit", "note"])
        for group in ("short", "long"):
            names = group_members(stats, group)
            shirts = sorted(p.stem for p in annotations.glob("*.json") if json.loads(p.read_text())["sleeve"] == group)
            if len(shirts) < 2 or len(names) < count:
                raise ValueError(f"Need two shirts and {count} people in {group}")
            for i, index in enumerate(np.linspace(0, len(names)-1, count, dtype=int)):
                name = names[index]
                shirt = shirts[i % len(shirts)]
                if shirt == name:
                    shirt = shirts[(i+1) % len(shirts)]
                person = load_person(root, name)
                garment = load_garment(root, shirt, annotations)
                require_match(person, garment, annotations)
                target = person.parse == UPPER_CLOTHES
                protected = np.isin(person.parse, OCCLUDERS)
                variants = VARIANTS
                if mediapipe:
                    from pose_input import prepare
                    _, person = prepare(root, name, None)
                    variants = {k: VARIANTS[k] for k in ("global", "piecewise", "adaptive")}
                for method, options in variants.items():
                    if options is None:
                        _, alpha = global_affine(person, garment)
                        fit, note = "", ""
                    else:
                        result = try_on(person, garment, **options)
                        alpha, fit, note = result.alpha, int(result.fitted), result.note
                    mask = alpha > 0.5
                    iou = (mask & target).sum() / (mask | target).sum()
                    uncovered = (target & ~mask).sum() / max(1, target.sum())
                    writer.writerow([group, name, shirt, method, round(iou, 6), round(uncovered, 6),
                                     (mask & protected).sum(), fit, note])
                stream.flush()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("data/viton/test"))
    parser.add_argument("--annotations", type=Path, default=Path("data/annotations"))
    parser.add_argument("--count", type=int, default=50, help="people per sleeve type")
    parser.add_argument("--out", type=Path, default=Path("results/benchmark.csv"))
    parser.add_argument("--mediapipe", action="store_true", help="Use MediaPipe pose and parsing with dataset scoring masks")
    args = parser.parse_args()
    if args.mediapipe and args.out == Path("results/benchmark.csv"):
        args.out = Path("results/mediapipe.csv")
    evaluate(**vars(args))
