import cv2
import numpy as np

from .data import GARMENT_LANDMARKS, KP


def draw_points(img, pts, names=None, color=(0, 0, 255), radius=5, font_scale=0.45):
    out = img.copy()
    for i, (x, y) in enumerate(pts):
        p = (int(round(x)), int(round(y)))
        cv2.circle(out, p, radius, color, -1)
        if names is not None:
            cv2.putText(out, names[i], (p[0] + 6, p[1] - 6), cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, 1)
    return out


def draw_triangles(img, pts, triangles, color=(0, 200, 0)):
    out = img.copy()
    for tri in triangles:
        poly = np.round(pts[tri]).astype(np.int32)
        cv2.polylines(out, [poly], True, color, 1, cv2.LINE_AA)
    return out


def draw_keypoints(img, keypoints, color=(255, 0, 0)):
    names = [k for k in KP if keypoints[KP[k], 2] > 0]
    pts = np.array([keypoints[KP[k], :2] for k in names])
    return draw_points(img, pts, names, color, radius=4)


def titled(img, title):
    out = img.copy()
    cv2.rectangle(out, (0, 0), (out.shape[1], 36), (255, 255, 255), -1)
    cv2.putText(out, title, (8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
    return out


def to_bgr(img):
    if img.ndim == 2:
        img = np.clip(img * 255 if img.dtype != np.uint8 else img, 0, 255).astype(np.uint8)
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    return img


def hstack_height(images, height):
    resized = [cv2.resize(to_bgr(im), (int(im.shape[1] * height / im.shape[0]), height), interpolation=cv2.INTER_AREA) for im in images]
    return np.hstack(resized)


def debug_panel(person, garment, result, height=640):
    n = len(GARMENT_LANDMARKS)
    targets = draw_keypoints(person.image, person.keypoints)
    targets = draw_points(targets, result.targets, GARMENT_LANDMARKS, (0, 0, 255))
    shirt = draw_triangles(garment.image, result.src_pts, result.triangles)
    shirt = draw_points(shirt, result.src_pts[:n], GARMENT_LANDMARKS, (0, 0, 255))
    on_body = draw_triangles(person.image, result.dst_pts, result.triangles)
    bad = result.triangles[result.flipped]
    if len(bad):
        on_body = draw_triangles(on_body, result.dst_pts, bad, (0, 0, 255))
    warped = np.where(result.warped_mask[..., None] > 0.5, result.warped_cloth, 128).astype(np.uint8)
    panels = [
        titled(targets, "keypoints + targets"),
        titled(shirt, "garment triangles"),
        titled(on_body, f"warped triangles ({len(bad)} flipped)"),
        titled(warped, "warped garment"),
        titled(to_bgr(result.alpha), "alpha"),
        titled(result.output, "output"),
    ]
    return hstack_height(panels, height)
