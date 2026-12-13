"""Map garment controls with a torso frame and two articulated arm chains."""
import numpy as np

from src.dataset import UPPER_LABELS
from src.garment import SIDES, TORSO


def unit(vector):
    length = np.linalg.norm(vector)
    if length < 1e-4:
        raise ValueError("Coincident landmarks in garment or pose")
    return vector / length


def perpendicular(direction):
    return np.array([-direction[1], direction[0]], np.float32)


def body_geometry(body):
    right, left = (body[f"{s}_shoulder"] for s in SIDES)
    hips = (body["right_hip"] + body["left_hip"]) / 2
    center = (right + left) / 2
    width = np.linalg.norm(left - right)
    across = unit(left - right)
    down = perpendicular(across)
    if np.dot(hips - center, down) < 0:
        down = -down
    length = max(float(np.dot(hips - center, down)), 0.65 * width)
    return center, across, down, width, length


def map_landmarks(source, body, sleeve, method="adaptive", parsing=None):
    center, across, down, width, length = body_geometry(body)
    origin = (source["left_shoulder"] + source["right_shoulder"]) / 2
    source_axis = source["left_shoulder"] - source["right_shoulder"]
    source_width = np.linalg.norm(source_axis)
    source_across = unit(source_axis)
    source_down = perpendicular(source_across)
    fixed = [(-.23, -.05), (0, .02), (.23, -.05), (-.54, 0), (.54, 0),
             (-.48, .33), (.48, .33), (-.47, 1), (.47, 1), (0, .55)]
    hem = (source["right_hem"] + source["left_hem"]) / 2
    source_depth = float(np.dot(hem - origin, source_down))
    if source_depth <= 1:
        raise ValueError("Garment hem must be below its shoulders")
    target = {}
    torso_names = TORSO + (("hem_center",) if sleeve == "long" else ())
    fit_width = width
    torso_depth = None
    if method == "adaptive" and parsing is not None:
        # Measure the clothed silhouette near the middle of the target torso.
        rows, cols = np.where(np.isin(parsing, UPPER_LABELS))
        if len(rows):
            offsets = np.column_stack((cols, rows)) - center
            depths = np.einsum("ij,j->i", offsets, down)
            lateral = np.einsum("ij,j->i", offsets, across)
            mid_torso = lateral[np.abs(depths - .55 * length) < .08 * length]
            torso = depths[np.abs(lateral) < .30 * width]
            if torso.size:
                torso_depth = float(np.clip(np.percentile(torso, 99.5), .60 * length, 1.30 * length))
            if len(mid_torso) > 20:
                contour_width = np.ptp(np.percentile(mid_torso, [5, 95]))
                fit_width = float(np.clip(contour_width, .8 * width, 1.15 * width))
    for name, (x, y) in zip(torso_names, fixed + [(0, 1)]):
        point = source[name] - origin
        if method == "adaptive":
            x = np.dot(point, source_across) / source_width
            y = np.dot(point, source_down) / source_depth
        local_width = fit_width if name.endswith(("armpit", "hem")) else width
        depth = length
        if method == "adaptive":
            depth = torso_depth if torso_depth is not None else length * np.clip(
                source_depth / source_width / 1.25, .72, 1.15)
        target[name] = center + x * local_width * across + y * depth * down

    for side in SIDES:
        shoulder, elbow, wrist = (body[f"{side}_{joint}"] for joint in ("shoulder", "elbow", "wrist"))
        upper = unit(elbow - shoulder)
        forearm = unit(wrist - elbow) if sleeve == "long" else upper
        sections = [("cuff", wrist, forearm, .12), ("elbow", elbow, upper + forearm, .16)]
        if sleeve == "short":
            sections = [("cuff", shoulder + .48 * (elbow - shoulder), upper, .20)]
        for section, midpoint, direction, ratio in sections:
            outer = f"{side}_{section}_outer"
            inner = f"{side}_{section}_inner"
            normal = perpendicular(unit(direction if np.linalg.norm(direction) > .01 else upper))
            outward = across if side == "left" else -across
            # For an extended horizontal arm, the outer edge is the upper edge.
            if np.dot(normal, outward - .25 * down) < 0:
                normal = -normal
            if method == "adaptive":
                ratio = np.clip(np.linalg.norm(source[outer] - source[inner]) / source_width, .08, .35)
                if sleeve == "short":
                    sleeve_root = (source[f"{side}_shoulder"] + source[f"{side}_armpit"]) / 2
                    source_cuff = (source[outer] + source[inner]) / 2
                    reach = np.clip(np.linalg.norm(source_cuff - sleeve_root) / source_width, .12, .65)
                    midpoint = shoulder + upper * max(reach * width, .30 * np.linalg.norm(elbow - shoulder))
            target[outer] = midpoint + normal * ratio * width / 2
            target[inner] = midpoint - normal * ratio * width / 2
            if section == "elbow":
                target[f"{side}_elbow_center"] = midpoint
    return {name: np.asarray(target[name], np.float32) for name in source}
