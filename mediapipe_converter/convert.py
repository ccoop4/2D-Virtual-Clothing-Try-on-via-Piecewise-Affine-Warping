"""Standalone RGB photo to VITON-style files. No tryon imports."""
import argparse
import json
from contextlib import ExitStack
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

MODELS = Path(__file__).parent / "models"
BODY25 = [0, None, 12, 14, 16, 11, 13, 15, None, 24, 26, 28, 23, 25, 27,
          5, 2, 8, 7, 31, None, 29, 32, None, 30]


def pose_points(landmarks, width, height):
    points = np.zeros((25, 3))
    for i, j in enumerate(BODY25):
        if j is not None:
            p = landmarks[j]
            points[i] = p.x * width, p.y * height, p.visibility
    points[1] = (points[2] + points[5]) / 2
    points[8] = (points[9] + points[12]) / 2
    return points


def parse_labels(classes, points):
    classes = np.squeeze(classes)
    labels = np.zeros(classes.shape, np.uint8)
    labels[classes == 1] = 2
    labels[classes == 3] = 13
    rows = np.arange(len(labels))[:, None]
    labels[(classes == 4) & (rows < points[8, 1])] = 5
    width = np.linalg.norm(points[2, :2] - points[5, :2])
    distances = []
    for start in (2, 5):
        line = np.ones_like(labels)
        arm = points[start:start+3, :2].round().astype(np.int32)
        cv2.polylines(line, [arm], False, 0, 1)
        distances.append(cv2.distanceTransform(line, cv2.DIST_L2, 5))
    right, left = distances
    skin = classes == 2
    arms = skin & (np.minimum(right, left) < 0.35 * width)
    labels[arms] = np.where(right[arms] < left[arms], 15, 14)
    labels[skin & ~arms & (rows < points[1, 1] + width * 0.3)] = 10
    return labels


class Converter(ExitStack):
    def __init__(self):
        super().__init__()
        if not all((MODELS / f).is_file() for f in ("heavy.task", "segment.tflite")):
            raise FileNotFoundError("Run python mediapipe_converter/download_models.py first.")
        import mediapipe as mp
        self.mp = mp
        vision = mp.tasks.vision
        def base(name):
            return mp.tasks.BaseOptions(model_asset_path=str(MODELS / name))
        with ExitStack() as stack:
            self.pose = stack.enter_context(vision.PoseLandmarker.create_from_options(
                vision.PoseLandmarkerOptions(base_options=base("heavy.task"))))
            self.segment = stack.enter_context(vision.ImageSegmenter.create_from_options(
                vision.ImageSegmenterOptions(base_options=base("segment.tflite"),
                                             output_category_mask=True, output_confidence_masks=False)))
            self.enter_context(stack.pop_all())

    def convert(self, photo, out, name, palette=None):
        image = ImageOps.pad(ImageOps.exif_transpose(photo).convert("RGB"), (768, 1024), color="white")
        frame = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=np.asarray(image))
        poses = self.pose.detect(frame).pose_landmarks
        if not poses:
            raise ValueError("No pose found. Use a front-facing photo showing shoulders, arms and hips.")
        points = pose_points(poses[0], *image.size)
        segmentation = self.segment.segment(frame)
        labels = parse_labels(segmentation.category_mask.numpy_view(), points)
        parse = Image.fromarray(labels)
        parse.putpalette(palette if palette is not None else [v for v in range(256) for _ in range(3)])
        out = Path(out)
        for folder in ("image", "image-parse-v3", "openpose_json"):
            (out / folder).mkdir(parents=True, exist_ok=True)
        image.save(out / "image" / f"{name}.jpg", quality=97)
        parse.save(out / "image-parse-v3" / f"{name}.png")
        meta = {"people": [{"pose_keypoints_2d": points.flatten().tolist()}]}
        (out / "openpose_json" / f"{name}_keypoints.json").write_text(json.dumps(meta))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("data/custom"))
    parser.add_argument("--palette", type=Path, help="example dataset parse PNG")
    args = parser.parse_args()
    palette = Image.open(args.palette).getpalette() if args.palette else None
    photos = sorted(args.input.iterdir()) if args.input.is_dir() else [args.input]
    with Converter() as converter:
        for path in photos:
            if path.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp"):
                with Image.open(path) as photo:
                    converter.convert(photo, args.out, path.stem, palette)
                print(path.stem)
