"""Load VITON-HD inputs while retaining the parsing PNG's palette indices."""
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

UPPER_LABELS = (5, 6, 7)


def read_image(path, mode=cv2.IMREAD_COLOR):
    image = cv2.imread(str(path), mode)
    if image is None:
        raise FileNotFoundError(f"Could not read {path}")
    return image


def load_example(root, split, person, garment):
    directory = Path(root) / split
    person_stem = Path(person).stem
    with Image.open(directory / "image-parse-v3" / f"{person_stem}.png") as image:
        parsing = np.array(image)
    subject = read_image(directory / "image" / person)
    if parsing.shape != subject.shape[:2]:
        raise ValueError("Expected a person-sized parsing image with integer class IDs")
    cloth = read_image(directory / "cloth" / garment)
    mask = read_image(directory / "cloth-mask" / garment, cv2.IMREAD_GRAYSCALE)
    if mask.shape != cloth.shape[:2]:
        raise ValueError("Garment and mask dimensions differ")
    return {
        "person": subject,
        "garment": cloth,
        "mask": (mask >= 128).astype(np.float32),
        "parsing": parsing,
        "agnostic": read_image(directory / "agnostic-v3.2" / person),
        "pose_path": directory / "openpose_json" / f"{person_stem}_keypoints.json",
        "pose_image": directory / "openpose_img" / f"{person_stem}_rendered.png",
    }
