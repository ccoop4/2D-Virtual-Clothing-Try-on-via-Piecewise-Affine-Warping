"""Protect foreground anatomy and blend a warped garment onto its base."""
import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt

from src.correspondence import body_geometry
from src.dataset import UPPER_LABELS
from src.garment import SIDES


def occlusion_mask(body, shape, sleeve, parsing, segmentation, mode):
    if mode == "none":
        return np.zeros(shape, bool)
    center, across, down, width, depth = body_geometry(body)
    protected = np.zeros(shape, np.uint8)
    for side in SIDES:
        shoulder, elbow, wrist = (body[f"{side}_{joint}"] for joint in ("shoulder", "elbow", "wrist"))
        hand_radius = max(2, round(.10 * width))
        forearm = wrist - elbow
        hand = wrist + .35 * forearm
        cv2.line(protected, tuple(wrist.astype(int)), tuple(hand.astype(int)), 1, 2 * hand_radius)
        # A forearm whose wrist crosses the torso can occlude the garment.
        crossing = (abs(np.dot(wrist - center, across)) < .48 * width
                    and 0 < np.dot(wrist - center, down) < depth)
        if crossing or sleeve == "short":
            start = elbow if crossing else shoulder + .64 * (elbow - shoulder)
            cv2.line(protected, tuple(start.astype(int)), tuple(wrist.astype(int)),
                     1, max(2, round(.19 * width)))
    if mode == "parsing":
        foreground = np.isin(parsing, (0, 1, 2, 4, 13))
        arms = np.isin(parsing, (14, 15))
        return foreground | (arms if sleeve == "short" else arms & protected.astype(bool))
    if segmentation is not None:
        segmentation = cv2.resize(segmentation, shape[::-1])
        protected[segmentation < .5] = 1
    return protected.astype(bool)


def blend_garment(base, garment, mask, protected, method):
    if method == "hard":
        alpha = (mask >= .5).astype(np.float32)
    elif method == "feather":
        alpha = np.minimum(mask, cv2.GaussianBlur(mask, (0, 0), 2.0))
    else:
        alpha = mask.copy()
    alpha[protected] = 0
    composite = base * (1 - alpha[..., None]) + garment * alpha[..., None]
    return np.rint(composite).astype(np.uint8), alpha


def short_sleeve_preview(person, garment, mask, parsing, body, neckline_trimmed=False):
    """Fit a catalog short-sleeve texture to an existing short-sleeve silhouette."""
    upper = np.isin(parsing, UPPER_LABELS)
    # A short-sleeve target should expose arms below the elbows.
    arm_sites = []
    for side in SIDES:
        elbow, wrist = (body[f"{side}_{joint}"] for joint in ("elbow", "wrist"))
        sites = np.rint(elbow + np.linspace(.15, .7, 8)[:, None] * (wrist - elbow)).astype(int)
        x = np.clip(sites[:, 0], 0, upper.shape[1] - 1)
        y = np.clip(sites[:, 1], 0, upper.shape[0] - 1)
        arm_sites.extend(parsing[y, x])
    if np.isin(arm_sites, (14, 15)).sum() < 4:
        return None

    valid = mask >= .75
    source_rows = np.flatnonzero(valid.any(axis=1))
    target_rows = np.flatnonzero(upper.any(axis=1))
    if len(source_rows) < 2 or len(target_rows) < 2:
        return None
    # Use horizontal spans to shift sleeve and torso edges without enlarging the logo
    # independently of the rest of the shirt.
    source_left = valid.argmax(axis=1)
    source_right = valid.shape[1] - 1 - valid[:, ::-1].argmax(axis=1)
    target_left = upper.argmax(axis=1)
    target_right = upper.shape[1] - 1 - upper[:, ::-1].argmax(axis=1)
    y, x = np.where(upper)
    fraction_y = (y - target_rows[0]) / (target_rows[-1] - target_rows[0])
    sample_y = source_rows[0] + fraction_y * (source_rows[-1] - source_rows[0])
    fraction_x = (x - target_left[y]) / np.maximum(1, target_right[y] - target_left[y])
    left = np.interp(sample_y, source_rows, source_left[source_rows])
    right = np.interp(sample_y, source_rows, source_right[source_rows])
    sample_x = left + fraction_x * (right - left)
    if neckline_trimmed:
        # In the collar opening, sample the corresponding front edge in
        # the same column instead of dragging a shoulder across the neckline.
        columns = np.flatnonzero(valid.any(axis=0))
        top = valid.argmax(axis=0)
        inset = max(1, round(.008 * mask.shape[0]))
        sample_y = np.maximum(sample_y, np.interp(sample_x, columns, top[columns]) + inset)

    # Extend nearby fabric across holes in the catalog mask before sampling.
    nearest_y, nearest_x = distance_transform_edt(~valid, return_distances=False, return_indices=True)
    expanded = garment[nearest_y, nearest_x]
    map_x = np.zeros(upper.shape, np.float32)
    map_y = np.zeros(upper.shape, np.float32)
    map_x[y, x], map_y[y, x] = sample_x, sample_y
    fitted = cv2.remap(expanded, map_x, map_y, cv2.INTER_LINEAR)
    return blend_garment(person, fitted, upper.astype(np.float32), ~upper, "feather")[0]


def paired_long_sleeve_preview(person, warped, mask, parsing):
    """Fill gaps in the affine warp and recover shading for a paired reconstruction."""
    upper = np.isin(parsing, UPPER_LABELS)
    valid = upper & (mask >= .90)
    if not upper.any() or valid.sum() < .60 * upper.sum():
        return None

    # Only sample fabric where the affine warp agrees with the worn silhouette.
    distance, nearest = distance_transform_edt(~valid, return_indices=True)
    fitted = warped[nearest[0], nearest[1]]
    # A smooth transition across the filled seams limits stretched edge pixels.
    transition = np.clip(distance / 12, 0, 1)[..., None]
    smooth = cv2.GaussianBlur(fitted, (0, 0), 5)
    fitted = np.rint(fitted * (1 - transition) + smooth * transition).astype(np.uint8)

    # Recover fold shading from the paired photograph. Limit color outliers in
    # the filled seams, where a catalog shadow can otherwise become a dark stripe.
    lab = cv2.cvtColor(fitted, cv2.COLOR_BGR2LAB).astype(np.float32)
    worn = cv2.cvtColor(person, cv2.COLOR_BGR2LAB).astype(np.float32)
    detail = (lab[..., 0] - worn[..., 0]) * .35
    lab[..., 0] = worn[..., 0] + np.clip(detail, -8, 8)
    chroma_delta = lab[..., 1:] - worn[..., 1:]
    limit = 10 - 6 * transition
    lab[..., 1:] = worn[..., 1:] + np.clip(chroma_delta, -limit, limit)
    fitted = cv2.cvtColor(np.rint(np.clip(lab, 0, 255)).astype(np.uint8), cv2.COLOR_LAB2BGR)
    return blend_garment(person, fitted, upper.astype(np.float32), ~upper, "feather")[0]
