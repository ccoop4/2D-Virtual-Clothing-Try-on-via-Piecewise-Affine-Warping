from dataclasses import dataclass

import cv2
import numpy as np

from .composite import OCCLUDERS, composite, fill_edge_gaps
from .data import GARMENT_LANDMARKS, UPPER_CLOTHES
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
    initial_targets: np.ndarray = None
    garment_mask: np.ndarray = None
    raw_warped_mask: np.ndarray = None
    trim_region: np.ndarray = None
    occluder_mask: np.ndarray = None
    person_mask: np.ndarray = None


def try_on(person, garment, ratios=None, sigma=2.0, fit_outline=True, neck_cut=True, occlusion=True, trim=True, cleanup=False):
    h, w = person.image.shape[:2]
    gh, gw = garment.image.shape[:2]
    targets = body_targets(person.keypoints, garment.landmarks, garment.sleeve, ratios)
    garment_mask = cut_neck_opening(garment.mask, garment.landmarks) if neck_cut else garment.mask
    fit = fit_to_outline(garment, person, targets, garment_mask) if fit_outline else None
    fitted = fit is not None and fit.ok

    if fitted:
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
    raw_mask = piecewise_affine_warp(garment_mask, src, dst, triangles, (w, h))

    trim_region = None
    mask = raw_mask
    if trim and fitted:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * CLIP_MARGIN + 1, 2 * CLIP_MARGIN + 1))
        trim_region = cv2.dilate(fit.person_mask.astype(np.uint8), kernel).astype(bool)
        mask = raw_mask * trim_region

    if cleanup:
        cloth, mask = fill_edge_gaps(cloth, mask, person.parse == UPPER_CLOTHES)

    occluders = OCCLUDERS if occlusion else ()
    output, alpha = composite(person.image, cloth, mask, person.parse, sigma, occluders)
    return TryOnResult(
        output, cloth, mask, alpha, dst[:len(GARMENT_LANDMARKS)], src, dst, triangles, flipped, fitted, note,
        initial_targets=targets,
        garment_mask=garment_mask,
        raw_warped_mask=raw_mask,
        trim_region=trim_region,
        occluder_mask=np.isin(person.parse, occluders),
        person_mask=fit.person_mask if fit is not None else None,
    )
