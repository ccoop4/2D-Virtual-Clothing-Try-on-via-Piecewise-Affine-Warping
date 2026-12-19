import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

BACKGROUND = 0
HAIR = 2
UPPER_CLOTHES = 5
PANTS = 9
NECK = 10
FACE = 13
LEFT_ARM = 14
RIGHT_ARM = 15

KP = {
    "nose": 0,
    "neck": 1,
    "r_shoulder": 2,
    "r_elbow": 3,
    "r_wrist": 4,
    "l_shoulder": 5,
    "l_elbow": 6,
    "l_wrist": 7,
    "mid_hip": 8,
    "r_hip": 9,
    "l_hip": 12,
}

REQUIRED_KEYPOINTS = ["neck", "r_shoulder", "l_shoulder", "r_elbow", "l_elbow", "r_hip", "l_hip"]

GARMENT_LANDMARKS = [
    "neck_r", "neck_l", "neck_front",
    "shoulder_r", "shoulder_l",
    "sleeve_out_r", "sleeve_out_l",
    "sleeve_in_r", "sleeve_in_l",
    "armpit_r", "armpit_l",
    "hem_r", "hem_l",
]

SLEEVE_TYPES = ("short", "long")


@dataclass
class Person:
    name: str
    image: np.ndarray
    keypoints: np.ndarray
    parse: np.ndarray


@dataclass
class Garment:
    name: str
    image: np.ndarray
    mask: np.ndarray
    landmarks: np.ndarray
    sleeve: str


def read_image(path):
    img = cv2.imread(str(path))
    if img is None:
        raise FileNotFoundError(path)
    return img


def read_keypoints(path):
    meta = json.loads(Path(path).read_text())
    if not meta.get("people"):
        raise ValueError(f"{path}: no people detected")
    return np.array(meta["people"][0]["pose_keypoints_2d"], dtype=np.float64).reshape(25, 3)


def read_parse(path):
    return np.array(Image.open(path))


def load_person(root, name):
    root = Path(root)
    image = read_image(root / "image" / f"{name}.jpg")
    keypoints = read_keypoints(root / "openpose_json" / f"{name}_keypoints.json")
    parse = read_parse(root / "image-parse-v3" / f"{name}.png")
    missing = [k for k in REQUIRED_KEYPOINTS if keypoints[KP[k], 2] <= 0]
    if missing:
        raise ValueError(f"{name}: missing keypoints {missing}")
    if parse.shape != image.shape[:2]:
        raise ValueError(f"{name}: parse {parse.shape} does not match image {image.shape[:2]}")
    return Person(name, image, keypoints, parse)


def annotation_path(annotations_dir, name):
    return Path(annotations_dir) / f"{name}.json"


def read_annotation(path):
    ann = json.loads(Path(path).read_text())
    missing = [n for n in GARMENT_LANDMARKS if n not in ann["points"]]
    if missing:
        raise ValueError(f"{path}: missing landmarks {missing}")
    if ann.get("sleeve") not in SLEEVE_TYPES:
        raise ValueError(f"{path}: sleeve must be one of {SLEEVE_TYPES}")
    landmarks = np.array([ann["points"][n] for n in GARMENT_LANDMARKS], dtype=np.float64)
    return landmarks, ann["sleeve"]


def write_annotation(path, cloth_name, sleeve, size, points):
    ann = {
        "cloth": f"{cloth_name}.jpg",
        "sleeve": sleeve,
        "size": list(size),
        "points": {n: [round(float(x), 1), round(float(y), 1)] for n, (x, y) in zip(GARMENT_LANDMARKS, points)},
    }
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(ann, indent=2) + "\n")


def load_garment(root, name, annotations_dir="data/annotations"):
    root = Path(root)
    image = read_image(root / "cloth" / f"{name}.jpg")
    mask_raw = cv2.imread(str(root / "cloth-mask" / f"{name}.jpg"), cv2.IMREAD_GRAYSCALE)
    if mask_raw is None:
        raise FileNotFoundError(root / "cloth-mask" / f"{name}.jpg")
    mask = (mask_raw >= 128).astype(np.float32)
    landmarks, sleeve = read_annotation(annotation_path(annotations_dir, name))
    return Garment(name, image, mask, landmarks, sleeve)
