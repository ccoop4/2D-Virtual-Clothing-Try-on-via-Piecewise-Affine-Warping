import cv2
import numpy as np
from scipy.spatial import Delaunay


def fit_affine(src, dst):
    a = np.hstack([src, np.ones((len(src), 1))])
    m, *_ = np.linalg.lstsq(a, dst, rcond=None)
    return m


def add_corners(src_pts, dst_pts, src_size):
    w, h = src_size
    corners = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float64)
    m = fit_affine(src_pts, dst_pts)
    corner_dst = np.hstack([corners, np.ones((4, 1))]) @ m
    return np.vstack([src_pts, corners]), np.vstack([dst_pts, corner_dst])


def signed_areas(points, triangles):
    a, b, c = points[triangles[:, 0]], points[triangles[:, 1]], points[triangles[:, 2]]
    return (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])


def triangulate(points, min_area=1e-3):
    tris = Delaunay(points).simplices
    return tris[np.abs(signed_areas(points, tris)) > min_area]


def triangles_over_mask(points, triangles, mask):
    h, w = mask.shape[:2]
    keep = []
    for i, tri in enumerate(triangles):
        p = points[tri]
        x0, y0 = np.maximum(np.floor(p.min(0)).astype(int), 0)
        x1, y1 = np.minimum(np.ceil(p.max(0)).astype(int) + 1, [w, h])
        if x1 <= x0 or y1 <= y0:
            continue
        tri_mask = np.zeros((y1 - y0, x1 - x0), np.uint8)
        cv2.fillConvexPoly(tri_mask, np.round((p - [x0, y0]) * 16).astype(np.int32), 1, cv2.LINE_8, 4)
        if (mask[y0:y1, x0:x1][tri_mask.astype(bool)] > 0).any():
            keep.append(i)
    return triangles[keep]


def triangles_centered_in_mask(points, triangles, mask):
    h, w = mask.shape[:2]
    c = points[triangles].mean(axis=1)
    x = np.clip(np.round(c[:, 0]).astype(int), 0, w - 1)
    y = np.clip(np.round(c[:, 1]).astype(int), 0, h - 1)
    return triangles[mask[y, x] > 0.5]


def flipped_first(src_pts, dst_pts, triangles):
    flipped = np.zeros(len(triangles), bool)
    flipped[flipped_triangles(src_pts, dst_pts, triangles)] = True
    return np.concatenate([triangles[flipped], triangles[~flipped]])


def flipped_triangles(src_pts, dst_pts, triangles):
    s = signed_areas(src_pts, triangles)
    d = signed_areas(dst_pts, triangles)
    return np.nonzero(np.sign(s) != np.sign(d))[0]


def piecewise_affine_warp(src_img, src_pts, dst_pts, triangles, out_size):
    w, h = out_size
    out = np.zeros((h, w) + src_img.shape[2:], dtype=src_img.dtype)
    for tri in triangles:
        s = src_pts[tri].astype(np.float32)
        d = dst_pts[tri].astype(np.float32)
        x0, y0 = np.maximum(np.floor(d.min(0)).astype(int), 0)
        x1, y1 = np.minimum(np.ceil(d.max(0)).astype(int) + 1, [w, h])
        if x1 <= x0 or y1 <= y0:
            continue
        offset = np.float32([x0, y0])
        m = cv2.getAffineTransform(s, d - offset)
        patch = cv2.warpAffine(src_img, m, (int(x1 - x0), int(y1 - y0)), flags=cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        tri_mask = np.zeros((y1 - y0, x1 - x0), np.uint8)
        cv2.fillConvexPoly(tri_mask, np.round((d - offset) * 16).astype(np.int32), 1, cv2.LINE_8, 4)
        sel = tri_mask.astype(bool)
        out[y0:y1, x0:x1][sel] = patch[sel]
    return out
