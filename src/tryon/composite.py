import cv2
import numpy as np

from .data import FACE, HAIR, LEFT_ARM, NECK, RIGHT_ARM

OCCLUDERS = (HAIR, FACE, NECK, LEFT_ARM, RIGHT_ARM)


def feathered_alpha(mask, sigma):
    mask = mask.astype(np.float32)
    if sigma <= 0:
        return mask
    return mask * cv2.GaussianBlur(mask, (0, 0), sigma)


def composite(person_img, cloth_img, cloth_mask, parse, sigma=2.0, occluders=OCCLUDERS):
    alpha = feathered_alpha(cloth_mask, sigma)
    alpha[np.isin(parse, occluders)] = 0
    a = alpha[..., None]
    out = person_img.astype(np.float32) * (1 - a) + cloth_img.astype(np.float32) * a
    return np.clip(out + 0.5, 0, 255).astype(np.uint8), alpha


def fill_edge_gaps(cloth, mask, shirt_region, radius=6):
    """Extend nearby fabric into narrow gaps inside the original shirt only."""
    covered = (mask > 0.5).astype(np.uint8)
    if not covered.any():
        return cloth, mask
    distance, labels = cv2.distanceTransformWithLabels(
        1 - covered, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL
    )
    gaps = shirt_region & (covered == 0) & (distance <= radius)
    extended = cloth.copy()
    extended[gaps] = cloth[covered != 0][labels[gaps] - 1]
    filled = mask.copy()
    filled[gaps] = 1
    return extended, filled
