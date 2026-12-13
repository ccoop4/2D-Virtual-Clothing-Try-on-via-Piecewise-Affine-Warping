"""Warp premultiplied texture and mask together to prevent edge halos."""
import cv2
import numpy as np
from scipy.spatial import Delaunay

from src.garment import SIDES, TORSO


def mesh(source):
    names = list(source)
    torso = [name for name in names if name in TORSO or name == "hem_center"]
    regions = [torso]
    for side in SIDES:
        regions.append([name for name in names if name.startswith(f"{side}_")
                        and not name.endswith(("neck", "hem"))])
    triangles = []
    for region in regions:
        indices = np.array([names.index(name) for name in region])
        local = Delaunay(np.array([source[name] for name in region]))
        triangles.extend(indices[local.simplices])
    return np.array(triangles)


def signed_area(triangle):
    a, b = triangle[1:] - triangle[0]
    return float(a[0] * b[1] - a[1] * b[0])


def warp_garment(garment, mask, source, target, output_shape, method="piecewise"):
    source_xy = np.array(list(source.values()), np.float32)
    target_xy = np.array([target[name] for name in source], np.float32)
    height, width = output_shape[:2]
    texture = np.dstack((garment.astype(np.float32) * mask[..., None], mask))
    statistics = {}
    if method == "global":
        design = np.column_stack((source_xy, np.ones(len(source_xy))))
        matrix, _, rank, _ = np.linalg.lstsq(design, target_xy, rcond=None)
        if rank < 3 or abs(np.linalg.det(matrix[:2])) < 1e-6:
            raise ValueError("Degenerate global affine transform")
        warped = cv2.warpAffine(texture, matrix.T, (width, height))
    elif method == "piecewise":
        triangles = mesh(source)
        map_x = np.full((height, width), -2, np.float32)
        map_y = map_x.copy()
        cover = np.zeros((height, width), np.uint16)
        source_cover = np.zeros(mask.shape, np.uint8)
        accepted = 0
        for indices in triangles:
            src, dst = source_xy[indices], target_xy[indices]
            source_area, destination_area = signed_area(src), signed_area(dst)
            if source_area * destination_area <= 0 or min(abs(source_area), abs(destination_area)) < 0.5:
                continue
            accepted += 1
            cv2.fillConvexPoly(source_cover, np.rint(src).astype(np.int32), 1)
            x0, y0 = np.maximum(np.floor(dst.min(axis=0)).astype(int), 0)
            x1, y1 = np.minimum(np.ceil(dst.max(axis=0)).astype(int) + 1, [width, height])
            if x1 <= x0 or y1 <= y0:
                continue
            yy, xx = np.mgrid[y0:y1, x0:x1]
            basis = np.column_stack((dst[1] - dst[0], dst[2] - dst[0]))
            offsets = np.stack((xx, yy), axis=-1) - dst[0]
            weights = np.einsum("...i,ji->...j", offsets, np.linalg.inv(basis))
            inside = (weights >= -1e-5).all(axis=-1) & (weights.sum(axis=-1) <= 1 + 1e-5)
            mapped = src[0] + np.einsum("ij,jk->ik", weights[inside], src[1:] - src[0])
            # Torso triangles are visited first and own overlaps.
            free = cover[yy[inside], xx[inside]] == 0
            y, x = yy[inside], xx[inside]
            map_x[y[free], x[free]], map_y[y[free], x[free]] = mapped[free].T
            cover[y, x] += 1
        if not accepted:
            raise ValueError("All target triangles were degenerate or flipped")
        warped = cv2.remap(texture, map_x, map_y, cv2.INTER_LINEAR)
        statistics = {
            "rejected_triangles": int(len(triangles) - accepted),
            "triangles": int(len(triangles)),
            "multiply_covered_pixels": int((cover > 1).sum()),
            "source_mask_coverage": float((source_cover * mask).sum() / max(mask.sum(), 1)),
        }
    else:
        raise ValueError(f"Unknown warp method {method}")
    alpha = np.clip(warped[..., 3], 0, 1)
    color = warped[..., :3] / np.maximum(alpha[..., None], 1e-6)
    return np.clip(np.rint(color), 0, 255).astype(np.uint8), alpha, statistics
