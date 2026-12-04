import numpy as np

from .data import GARMENT_LANDMARKS, KP

RATIOS = {
    "shoulder_out": 0.20,
    "shoulder_up": 0.06,
    "neck_along": 0.30,
    "neck_up": 0.12,
    "neck_front_down": 0.05,
    "armpit_out": 0.05,
    "armpit_down": 0.28,
    "hem_out": 0.10,
    "hem_down": 0.10,
    "min_sleeve_angle_deg": 8.0,
    "long_sleeve_half_width": 0.08,
}

IDX = {n: i for i, n in enumerate(GARMENT_LANDMARKS)}


def unit(v):
    n = np.linalg.norm(v)
    if n == 0:
        raise ValueError("zero-length vector")
    return v / n


def clamp_sleeve_direction(arm, down, out, min_angle_deg):
    side = unit(out - np.dot(out, down) * down)
    theta = np.arctan2(np.dot(arm, side), np.dot(arm, down))
    theta = np.clip(theta, np.deg2rad(min_angle_deg), np.deg2rad(150.0))
    return np.cos(theta) * down + np.sin(theta) * side


def garment_sleeve_lengths(garment_landmarks, side):
    g = garment_landmarks
    g_sw = np.linalg.norm(g[IDX["shoulder_l"]] - g[IDX["shoulder_r"]])
    outer = np.linalg.norm(g[IDX[f"sleeve_out_{side}"]] - g[IDX[f"shoulder_{side}"]]) / g_sw
    inner = np.linalg.norm(g[IDX[f"sleeve_in_{side}"]] - g[IDX[f"armpit_{side}"]]) / g_sw
    return outer, inner


def body_targets(keypoints, garment_landmarks, sleeve, ratios=None):
    r = {**RATIOS, **(ratios or {})}

    def p(k):
        if keypoints[KP[k], 2] <= 0:
            raise ValueError(f"keypoint {k} missing")
        return keypoints[KP[k], :2].astype(np.float64)

    neck = p("neck")
    mid_hip = (p("r_hip") + p("l_hip")) / 2
    torso_center = (neck + mid_hip) / 2
    sw = np.linalg.norm(p("l_shoulder") - p("r_shoulder"))
    tl = np.linalg.norm(mid_hip - neck)
    down = unit(mid_hip - neck)

    targets = {"neck_front": neck + r["neck_front_down"] * tl * down}
    for side in ("r", "l"):
        shoulder = p(f"{side}_shoulder")
        out = unit(shoulder - neck)
        hip = p(f"{side}_hip")
        targets[f"shoulder_{side}"] = shoulder + r["shoulder_out"] * sw * out - r["shoulder_up"] * tl * down
        targets[f"neck_{side}"] = neck + r["neck_along"] * (shoulder - neck) - r["neck_up"] * tl * down
        targets[f"armpit_{side}"] = shoulder + r["armpit_out"] * sw * out + r["armpit_down"] * tl * down
        targets[f"hem_{side}"] = hip + r["hem_out"] * sw * unit(hip - mid_hip) + r["hem_down"] * tl * down

    body_sw = np.linalg.norm(targets["shoulder_l"] - targets["shoulder_r"])
    for side in ("r", "l"):
        shoulder = p(f"{side}_shoulder")
        elbow = p(f"{side}_elbow")
        out = unit(shoulder - neck)
        if sleeve == "short":
            direction = clamp_sleeve_direction(unit(elbow - shoulder), down, out, r["min_sleeve_angle_deg"])
            outer, inner = garment_sleeve_lengths(garment_landmarks, side)
            targets[f"sleeve_out_{side}"] = targets[f"shoulder_{side}"] + outer * body_sw * direction
            targets[f"sleeve_in_{side}"] = targets[f"armpit_{side}"] + inner * body_sw * direction
        elif sleeve == "long":
            wrist = p(f"{side}_wrist")
            axis = wrist - elbow
            normal = unit(np.array([-axis[1], axis[0]]))
            if np.dot(normal, wrist - torso_center) < 0:
                normal = -normal
            half = r["long_sleeve_half_width"] * sw
            targets[f"sleeve_out_{side}"] = wrist + half * normal
            targets[f"sleeve_in_{side}"] = wrist - half * normal
        else:
            raise ValueError(f"unknown sleeve type {sleeve}")

    return np.array([targets[n] for n in GARMENT_LANDMARKS])
