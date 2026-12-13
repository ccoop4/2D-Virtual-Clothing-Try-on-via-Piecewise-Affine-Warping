"""Annotate flat garments in pixel coordinates using anatomical side names."""
import json

import cv2
import matplotlib.pyplot as plt
import numpy as np

TORSO = ("right_neck", "neck_center", "left_neck", "right_shoulder",
         "left_shoulder", "right_armpit", "left_armpit", "right_hem",
         "left_hem", "torso_center")
CUFFS = ("cuff_outer", "cuff_inner")
ELBOWS = ("elbow_outer", "elbow_inner", "elbow_center")
SIDES = ("right", "left")


def landmark_names(sleeve):
    names = TORSO + tuple(f"{side}_{point}" for side in SIDES for point in CUFFS)
    if sleeve == "long":
        names += ("hem_center",) + tuple(f"{side}_{point}" for side in SIDES for point in ELBOWS)
    return names


def load_annotation(path, shape):
    data = json.loads(path.read_text())
    sleeve = data["sleeve"]
    if sleeve not in ("short", "long") or data["image_size"] != list(shape[:2][::-1]):
        raise ValueError(f"Incompatible annotation or image dimensions in {path}")
    points = {name: np.asarray(data["points"][name], np.float32) for name in landmark_names(sleeve)}
    coordinates = np.array(list(points.values()))
    height, width = shape[:2]
    if (coordinates.shape != (len(points), 2) or not np.isfinite(coordinates).all()
            or (coordinates < 0).any() or (coordinates >= [width, height]).any()
            or len(np.unique(coordinates, axis=0)) != len(points)):
        raise ValueError(f"Expected unique, finite pixel landmarks inside the image in {path}")
    neckline = np.asarray(data.get("front_neckline", []), dtype=np.float32)
    if neckline.size and (
            neckline.ndim != 2 or neckline.shape[1] != 2 or len(neckline) < 3
            or not np.isfinite(neckline).all() or (neckline < 0).any()
            or (neckline >= [width, height]).any() or (np.diff(neckline[:, 0]) <= 0).any()):
        raise ValueError(f"Expected a front neckline traced from image-left to image-right in {path}")
    return sleeve, points, neckline


def annotate_garment(garment, sleeve, path):
    fig, ax = plt.subplots(figsize=(8, 9))
    ax.imshow(cv2.cvtColor(garment, cv2.COLOR_BGR2RGB))
    points = {}
    # Derive center controls from the matching boundary controls.
    auto = {"hem_center": ("right_hem", "left_hem")}
    auto.update({f"{s}_elbow_center": (f"{s}_elbow_outer", f"{s}_elbow_inner") for s in SIDES})
    try:
        for name in landmark_names(sleeve):
            if name in auto:
                first, second = auto[name]
                points[name] = np.mean([points[first], points[second]], axis=0).tolist()
                continue
            ax.set_title(f"Click {name.replace('_', ' ')} · anatomical right is image-left")
            fig.canvas.draw_idle()
            clicked = fig.ginput(1, timeout=0)
            if not clicked:
                raise ValueError("Annotation canceled")
            points[name] = list(clicked[0])
            ax.plot(*clicked[0], "r.")
    finally:
        plt.close(fig)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"sleeve": sleeve, "image_size": list(garment.shape[:2][::-1]),
                                "points": points}, indent=2) + "\n")


def repair_garment_mask(mask, points, sleeve):
    """Restore the annotated silhouette when a mask retains only a garment's print."""
    boundary = ["right_neck", "neck_center", "left_neck"]
    for side in ("left", "right"):
        edge = [f"{side}_shoulder", f"{side}_cuff_outer", f"{side}_cuff_inner",
                f"{side}_armpit", f"{side}_hem"]
        if sleeve == "long":
            edge.insert(1, f"{side}_elbow_outer")
            edge.insert(4, f"{side}_elbow_inner")
        boundary.extend(edge if side == "left" else reversed(edge))
    outline = np.zeros(mask.shape, np.uint8)
    vertices = np.rint([points[name] for name in boundary]).astype(np.int32)
    cv2.fillPoly(outline, [vertices], 1)
    expected = outline.sum()
    repair = expected > 0 and (mask * outline).sum() < .65 * expected
    if repair:
        return np.maximum(mask, outline).astype(np.float32), True
    return mask, False


def front_panel_mask(mask, neckline):
    """Remove the catalog view of the inside-back collar above the front neckline."""
    if not neckline.size:
        return mask
    x = np.arange(int(np.ceil(neckline[0, 0])), int(np.floor(neckline[-1, 0])) + 1)
    front_edge = np.interp(x, neckline[:, 0], neckline[:, 1])
    front = mask.copy()
    front[:, x] *= np.arange(mask.shape[0])[:, None] >= front_edge
    return front
