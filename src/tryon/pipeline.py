from dataclasses import dataclass

import cv2
import numpy as np

from .composite import composite
from .data import GARMENT_LANDMARKS
from .fit import cut_neck_opening, fit_to_outline
from .landmarks import body_targets
from .warp import (add_corners, flipped_first, flipped_triangles, piecewise_affine_warp, triangles_centered_in_mask,
                   triangles_over_mask, triangulate)

CLIP_MARGIN = 7


@dataclass
class TryOnResult:
    output: np.ndarray
    warped_cloth: np.ndarray
    warped_mask: np.ndarray
    alpha: np.ndarray
    targets: np.ndarray
    src_pts: np.ndarray
    dst_pts: np.ndarray
    triangles: np.ndarray
    flipped: np.ndarray
    fitted: bool
    note: str


def try_on(person, garment, ratios=None, sigma=2.0, fit_outline=True):
    h, w = person.image.shape[:2]
    gh, gw = garment.image.shape[:2]
    targets = body_targets(person.keypoints, garment.landmarks, garment.sleeve, ratios)
    garment_mask = cut_neck_opening(garment.mask, garment.landmarks)
    fit = fit_to_outline(garment, person, targets, garment_mask) if fit_outline else None

    if fit is not None and fit.ok:
        src, dst = fit.src, fit.dst
        triangles = triangles_centered_in_mask(src, triangulate(src), garment_mask)
        note = "fitted to the person's shirt outline"
    else:
        src, dst = add_corners(garment.landmarks, targets, (gw, gh))
        triangles = triangles_over_mask(src, triangulate(src), garment_mask)
        note = "keypoint targets only" if fit is None else f"outline fit failed ({fit.reason}); used keypoint targets"

    triangles = flipped_first(src, dst, triangles)
    flipped = flipped_triangles(src, dst, triangles)
    cloth = piecewise_affine_warp(garment.image, src, dst, triangles, (w, h))
    mask = piecewise_affine_warp(garment_mask, src, dst, triangles, (w, h))
    if fit is not None and fit.ok:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * CLIP_MARGIN + 1, 2 * CLIP_MARGIN + 1))
        mask = mask * cv2.dilate(fit.person_mask.astype(np.uint8), kernel)
    output, alpha = composite(person.image, cloth, mask, person.parse, sigma)
    final_targets = dst[:len(GARMENT_LANDMARKS)]
    return TryOnResult(output, cloth, mask, alpha, final_targets, src, dst, triangles, flipped,
                       fit is not None and fit.ok, note)
