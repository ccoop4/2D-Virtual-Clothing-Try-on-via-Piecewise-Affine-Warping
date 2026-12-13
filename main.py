"""Run the VITON-HD virtual try-on pipeline and its ablations."""
import argparse
import csv
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from skimage.metrics import structural_similarity

from src.blending import (blend_garment, occlusion_mask, paired_long_sleeve_preview,
                          short_sleeve_preview)
from src.correspondence import map_landmarks
from src.dataset import UPPER_LABELS, load_example, read_image
from src.garment import annotate_garment, front_panel_mask, load_annotation, repair_garment_mask
from src.pose import mediapipe_pose, openpose
from src.warping import mesh, warp_garment

ROOT = Path(__file__).resolve().parent
DEMO = "05006_00.jpg"


def draw_points(image, points, triangles=()):
    overlay = image.copy()
    coordinates = np.rint(list(points.values())).astype(np.int32)
    for triangle in triangles:
        cv2.polylines(overlay, [coordinates[triangle]], True, (60, 180, 255), 1, cv2.LINE_AA)
    for (x, y), name in zip(coordinates, points):
        cv2.circle(overlay, (x, y), 4, (0, 70, 255), -1)
        cv2.putText(overlay, name, (x + 4, y - 5), cv2.FONT_HERSHEY_SIMPLEX,
                    .34, (40, 220, 40), 1, cv2.LINE_AA)
    return overlay


def write_image(path, image):
    if not cv2.imwrite(str(path), image):
        raise OSError(f"Could not write {path}")


def run(args, person_name, garment_name):
    example = load_example(args.dataset, args.split, person_name, garment_name)
    person, garment = example["person"], example["garment"]
    garment_mask, parsing = example["mask"], example["parsing"]
    garment_stem, person_stem = Path(garment_name).stem, Path(person_name).stem
    sleeve, source, neckline = load_annotation(args.annotations / f"{garment_stem}.json", garment.shape)
    garment_mask, repaired = repair_garment_mask(garment_mask, source, sleeve)
    garment_mask = front_panel_mask(garment_mask, neckline)
    settings = [(args.pose, args.mapping, args.warp, args.occlusion, args.blend)]
    if args.compare:
        settings = [
            (args.pose, "adaptive", "piecewise", "parsing", "feather"),
            (args.pose, "adaptive", "global", "parsing", "feather"),
            (args.pose, "adaptive", "piecewise", "none", "feather"),
            (args.pose, "adaptive", "piecewise", "geometric", "feather"),
            (args.pose, "adaptive", "piecewise", "parsing", "hard"),
            (args.pose, "adaptive", "piecewise", "parsing", "alpha"),
            (args.pose, "fixed", "piecewise", "parsing", "feather"),
        ]
        if args.model:
            alternative = "mediapipe" if args.pose == "openpose" else "openpose"
            settings.append((alternative, "adaptive", "piecewise", "parsing", "feather"))
    pair_dir = args.output / f"{args.split}_{person_stem}__{garment_stem}"
    pair_dir.mkdir(parents=True, exist_ok=True)
    triangles = mesh(source)
    write_image(pair_dir / "source_mask.png", (garment_mask * 255).astype(np.uint8))
    write_image(pair_dir / "source_mesh.png", draw_points(garment, source, triangles))
    poses, rows = {}, []
    for pose, mapping, warp, occlusion, blend in settings:
        label = "_".join((pose, mapping, warp, occlusion, blend, args.base))
        row = dict(person=person_name, garment=garment_name, variant=label)
        rows.append(row)
        try:
            if pose not in poses:
                start = perf_counter()
                if pose == "mediapipe":
                    body, confidence, segmentation = mediapipe_pose(person, args.model)
                else:
                    body, confidence = openpose(example["pose_path"])
                    segmentation = None
                invalid = [name for name in body if not np.isfinite(body[name]).all()
                           or not np.isfinite(confidence[name]) or confidence[name] < .08]
                if invalid and (sleeve == "long" or any(not name.endswith("_wrist") for name in invalid)):
                    raise ValueError(f"Missing or low-confidence pose landmarks: {', '.join(invalid)}")
                # Short-sleeve fitting only needs the wrist for occlusion.
                for name in invalid:
                    side = name.split("_", 1)[0]
                    shoulder, elbow = (body[f"{side}_{joint}"] for joint in ("shoulder", "elbow"))
                    body[name] = elbow + .8 * (elbow - shoulder)
                poses[pose] = body, confidence, segmentation, perf_counter() - start
            body, confidence, segmentation, pose_time = poses[pose]
            start = perf_counter()
            target = map_landmarks(source, body, sleeve, mapping, parsing)
            warped, alpha, diagnostics = warp_garment(garment, garment_mask, source, target, person.shape, warp)
            protected = occlusion_mask(body, person.shape[:2], sleeve, parsing, segmentation, occlusion)
            base = example["agnostic"] if args.base == "agnostic" else person
            if args.base == "agnostic":
                base = np.where(protected[..., None], person, base)
            final, composite_alpha = blend_garment(base, warped, alpha, protected, blend)
            row["pose_seconds"] = round(pose_time, 4)
            row["render_seconds"] = round(perf_counter() - start, 4)
            original_upper = np.isin(parsing, UPPER_LABELS)
            predicted = composite_alpha >= .5
            row["old_garment_uncovered_fraction"] = float((original_upper & ~predicted).sum()
                                                          / max(original_upper.sum(), 1))
            if person_name == garment_name and original_upper.any():
                row["garment_iou"] = float((original_upper & predicted).sum()
                                           / (original_upper | predicted).sum())
                _, similarity = structural_similarity(person, final, channel_axis=-1,
                                                      data_range=255, full=True)
                row["garment_ssim"] = float(similarity[original_upper].mean())
            diagnostics["source_mask_repaired"] = repaired
            diagnostics["front_neckline_trimmed"] = bool(neckline.size)
            row.update(diagnostics)
            if len(poses) == 2:
                poses_pair = list(poses.values())
                other, other_scores = poses_pair[0][:2]
                current, current_scores = poses_pair[1][:2]
                errors = [np.linalg.norm(other[n] - current[n]) for n in current
                          if min(other_scores[n], current_scores[n]) >= .08]
                if errors:
                    row["pose_mean_disagreement_px"] = float(np.mean(errors))
            directory = pair_dir / label
            directory.mkdir(exist_ok=True)
            for name, image in {
                "result": final, "warped": warped, "warped_mask": np.rint(alpha * 255).astype(np.uint8),
                "composite_mask": np.rint(composite_alpha * 255).astype(np.uint8),
                "occlusion_mask": protected.astype(np.uint8) * 255,
                "pose": draw_points(person, body),
                "target_mesh": draw_points(person, target, triangles if warp == "piecewise" else ()),
            }.items():
                write_image(directory / f"{name}.png", image)
            if (mapping, warp, occlusion, blend) == ("adaptive", "piecewise", "parsing", "feather"):
                preview = None
                if sleeve == "short":
                    preview = short_sleeve_preview(
                        person, garment, garment_mask, parsing, body, neckline_trimmed=bool(neckline.size))
                elif person_name == garment_name:
                    preview = paired_long_sleeve_preview(person, warped, alpha, parsing)
                if preview is not None:
                    write_image(directory / "silhouette_preview.png", preview)
            info = {"body": {k: v.tolist() for k, v in body.items()},
                    "confidence": {k: float(v) for k, v in confidence.items()},
                    "target": {k: v.tolist() for k, v in target.items()},
                    "diagnostics": diagnostics}
            (directory / "landmarks.json").write_text(json.dumps(info, indent=2) + "\n")
            print(directory / "result.png")
        except (ValueError, OSError, ImportError, RuntimeError) as error:
            row["error"] = str(error)
            print(f"{person_name} / {garment_name} / {label}: {error}")
    return rows


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=ROOT / "archive-2")
    parser.add_argument("--split", choices=("test", "train"), default="test")
    parser.add_argument("--person", default=DEMO)
    parser.add_argument("--garment")
    parser.add_argument("--annotations", type=Path, default=ROOT / "annotations")
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    parser.add_argument("--annotate", choices=("short", "long"))
    parser.add_argument("--pose", choices=("openpose", "mediapipe"), default="openpose")
    parser.add_argument("--model", type=Path, help="MediaPipe Pose Landmarker .task file")
    parser.add_argument("--mapping", choices=("adaptive", "fixed"), default="adaptive")
    parser.add_argument("--warp", choices=("piecewise", "global"), default="piecewise")
    parser.add_argument("--occlusion", choices=("parsing", "geometric", "none"), default="parsing")
    parser.add_argument("--blend", choices=("hard", "alpha", "feather"), default="feather")
    parser.add_argument("--base", choices=("original", "agnostic"), default="original")
    parser.add_argument("--compare", action="store_true", help="Run one-factor ablations")
    parser.add_argument("--batch", type=Path, help="File of person and garment filenames, one pair per line")
    args = parser.parse_args()
    if args.pose == "mediapipe" and not args.model:
        parser.error("--pose mediapipe requires --model")
    if args.batch and args.annotate:
        parser.error("--annotate takes one garment at a time")
    return args


def main():
    args = parse_args()
    garment_name = args.garment or args.person
    try:
        if args.annotate:
            garment = read_image(args.dataset / args.split / "cloth" / garment_name)
            annotate_garment(garment, args.annotate, args.annotations / f"{Path(garment_name).stem}.json")
            return 0
        pairs = [(args.person, garment_name)]
        if args.batch:
            pairs = [line.split() for line in args.batch.read_text().splitlines()
                     if line.strip() and not line.lstrip().startswith("#")]
        if not pairs or any(len(pair) != 2 for pair in pairs):
            raise ValueError("Expected one person filename and one garment filename per batch row")
        results = []
        for person, garment in pairs:
            try:
                results.extend(run(args, person, garment))
            except (ValueError, OSError, KeyError) as error:
                results.append(dict(person=person, garment=garment, error=str(error)))
                print(f"{person} / {garment}: {error}")
        args.output.mkdir(parents=True, exist_ok=True)
        fields = list(dict.fromkeys(key for row in results for key in row))
        with (args.output / "metrics.csv").open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=fields)
            writer.writeheader()
            writer.writerows(results)
        return int(any("error" in row for row in results))
    except (ValueError, OSError) as error:
        print(error)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
