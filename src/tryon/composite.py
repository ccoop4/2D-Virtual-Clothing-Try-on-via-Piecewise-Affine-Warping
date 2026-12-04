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
