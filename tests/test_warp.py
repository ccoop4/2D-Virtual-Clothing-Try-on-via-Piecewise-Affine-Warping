import cv2
import numpy as np

from tryon.data import GARMENT_LANDMARKS
from tryon.fit import cut_neck_opening
from tryon.landmarks import body_targets
from tryon.warp import add_corners, flipped_triangles, piecewise_affine_warp, triangulate


def make_image(w=200, h=260, seed=0):
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, (h, w, 3), dtype=np.uint8)


def landmark_points(w=200, h=260, seed=1):
    rng = np.random.default_rng(seed)
    return np.column_stack([rng.uniform(20, w - 20, 12), rng.uniform(20, h - 20, 12)])


def test_identity_warp_returns_input():
    img = make_image()
    h, w = img.shape[:2]
    pts = landmark_points(w, h)
    src, dst = add_corners(pts, pts, (w, h))
    tris = triangulate(src)
    out = piecewise_affine_warp(img, src, dst, tris, (w, h))
    assert np.array_equal(out, img)


def test_global_affine_matches_warp_affine():
    img = make_image()
    h, w = img.shape[:2]
    pts = landmark_points(w, h)
    m = np.array([[0.9, 0.1, 12.0], [-0.05, 1.1, 8.0]])
    moved = pts @ m[:, :2].T + m[:, 2]
    src, dst = add_corners(pts, moved, (w, h))
    tris = triangulate(src)
    out = piecewise_affine_warp(img, src, dst, tris, (w, h))
    ref = cv2.warpAffine(img, m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    inner = (slice(40, h - 40), slice(40, w - 40))
    diff = np.abs(out[inner].astype(int) - ref[inner].astype(int))
    assert diff.max() <= 1


def test_flip_is_detected():
    pts = np.array([[0, 0], [10, 0], [0, 10], [10, 10]], dtype=float)
    tris = triangulate(pts)
    assert len(flipped_triangles(pts, pts, tris)) == 0
    mirrored = pts.copy()
    mirrored[:, 0] *= -1
    assert len(flipped_triangles(pts, mirrored, tris)) == len(tris)


def frontal_keypoints():
    kps = np.zeros((25, 3))
    coords = {
        1: (384, 250), 2: (300, 260), 3: (285, 400), 4: (280, 530),
        5: (468, 260), 6: (483, 400), 7: (488, 530), 9: (330, 560), 12: (438, 560),
    }
    for i, (x, y) in coords.items():
        kps[i] = (x, y, 0.9)
    return kps


FLAT_TSHIRT = {
    "neck_r": (253, 157), "neck_l": (490, 160), "neck_front": (372, 245),
    "shoulder_r": (125, 235), "shoulder_l": (620, 215),
    "sleeve_out_r": (72, 465), "sleeve_out_l": (695, 455),
    "sleeve_in_r": (178, 485), "sleeve_in_l": (590, 482),
    "armpit_r": (188, 428), "armpit_l": (578, 462),
    "hem_r": (192, 848), "hem_l": (580, 852),
}


def flat_tshirt_landmarks():
    return np.array([FLAT_TSHIRT[n] for n in GARMENT_LANDMARKS], dtype=float)


def test_body_targets_sides_and_shape():
    kps = frontal_keypoints()
    for sleeve in ("short", "long"):
        t = body_targets(kps, flat_tshirt_landmarks(), sleeve)
        assert t.shape == (len(GARMENT_LANDMARKS), 2)
        idx = {n: i for i, n in enumerate(GARMENT_LANDMARKS)}
        for part in ("neck", "shoulder", "sleeve_out", "armpit", "hem"):
            assert t[idx[f"{part}_r"], 0] < t[idx[f"{part}_l"], 0]
        assert t[idx["neck_r"], 0] < t[idx["neck_front"], 0] < t[idx["neck_l"], 0]
        assert t[idx["sleeve_out_r"], 0] < t[idx["sleeve_in_r"], 0]
        assert t[idx["sleeve_out_l"], 0] > t[idx["sleeve_in_l"], 0]


def test_short_sleeves_do_not_fold_when_arms_hang_inward():
    kps = frontal_keypoints()
    kps[3, :2] = (330, 400)
    kps[6, :2] = (440, 400)
    g = flat_tshirt_landmarks()
    t = body_targets(kps, g, "short")
    src, dst = add_corners(g, t, (768, 1024))
    tris = triangulate(src)
    inner = [i for i, tri in enumerate(tris) if (tri < len(GARMENT_LANDMARKS)).all()]
    assert not set(flipped_triangles(src, dst, tris)) & set(inner)


def test_neck_opening_cut_removes_only_the_inside_view():
    mask = np.zeros((1024, 768), np.float32)
    mask[150:860, 100:680] = 1
    cut = cut_neck_opening(mask, flat_tshirt_landmarks())
    assert cut[200, 372] == 0
    assert cut[300, 372] == 1
    assert cut[170, 200] == 1
    assert cut[170, 560] == 1
    assert cut[600, 372] == 1
