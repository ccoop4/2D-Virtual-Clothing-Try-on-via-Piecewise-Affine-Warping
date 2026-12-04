from dataclasses import dataclass

import cv2
import numpy as np

from .data import GARMENT_LANDMARKS, HAIR, KP, UPPER_CLOTHES

OUTLINE_ORDER = [
    "neck_r", "shoulder_r", "sleeve_out_r", "sleeve_in_r", "armpit_r", "hem_r",
    "hem_l", "armpit_l", "sleeve_in_l", "sleeve_out_l", "shoulder_l", "neck_l", "neck_front",
]
PLACED = {"armpit_r", "armpit_l", "neck_front"}
SNAPPED = [n for n in OUTLINE_ORDER if n not in PLACED]
SAMPLES_PER_SEGMENT = 6
MAX_SNAP = 0.6
ARMPIT_SEARCH = (0.05, 0.6)
NECK_FRONT_SEARCH = (0.1, 0.9)
CURVE_POINTS = 40


@dataclass
class OutlineFit:
    ok: bool
    src: np.ndarray
    dst: np.ndarray
    reason: str = ""
    person_mask: np.ndarray = None


def neckline_curve(neck_r, neck_front, neck_l, n=CURVE_POINTS):
    control = 2 * neck_front - (neck_r + neck_l) / 2
    t = np.linspace(0, 1, n)[:, None]
    return (1 - t) ** 2 * neck_r + 2 * (1 - t) * t * control + t ** 2 * neck_l


def cut_neck_opening(mask, landmarks):
    i = {n: GARMENT_LANDMARKS.index(n) for n in ("neck_r", "neck_front", "neck_l")}
    a, f, b = landmarks[i["neck_r"]], landmarks[i["neck_front"]], landmarks[i["neck_l"]]
    curve = neckline_curve(a, f, b)
    poly = np.vstack([curve, [[b[0], 0], [a[0], 0]]])
    opening = np.zeros(mask.shape[:2], np.uint8)
    cv2.fillPoly(opening, [np.round(poly).astype(np.int32)], 1)
    out = mask.copy()
    out[opening.astype(bool)] = 0
    return out


def largest_component(mask):
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    if n <= 1:
        return np.zeros(mask.shape, bool)
    return labels == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))


def outer_contour(mask):
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return None
    return max(contours, key=cv2.contourArea)[:, 0, :].astype(np.float64)


def person_shirt_mask(parse, keypoints):
    shirt = parse == UPPER_CLOTHES
    hair = parse == HAIR
    neck_y = int(keypoints[KP["neck"], 1])
    xs = sorted([int(keypoints[KP["r_shoulder"], 0]), int(keypoints[KP["l_shoulder"], 0])])
    hair[:neck_y] = False
    hair[:, :xs[0]] = False
    hair[:, xs[1]:] = False
    m = cv2.morphologyEx((shirt | hair).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    return largest_component(m)


def snap(points, contour):
    d = np.linalg.norm(contour[None, :, :] - points[:, None, :], axis=2)
    idx = d.argmin(axis=1)
    return idx, d[np.arange(len(points)), idx]


def cyclic_direction(indices, n):
    nxt = np.roll(indices, -1)
    fwd = (nxt - indices) % n
    if (fwd > 0).all() and fwd.sum() == n:
        return 1
    bwd = (indices - nxt) % n
    if (bwd > 0).all() and bwd.sum() == n:
        return -1
    return 0


def path(contour, i, j, direction):
    n = len(contour)
    steps = ((j - i) * direction) % n
    idx = (i + direction * np.arange(steps + 1)) % n
    pts = contour[idx]
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
    return idx, pts, s


def path_samples(contour, i, j, direction, k):
    _, pts, s = path(contour, i, j, direction)
    if s[-1] == 0:
        return np.empty((0, 2))
    t = s[-1] * np.arange(1, k + 1) / (k + 1)
    return np.column_stack([np.interp(t, s, pts[:, 0]), np.interp(t, s, pts[:, 1])])


def hem_guess(person_mask, target, band=5):
    h, w = person_mask.shape
    x = int(round(target[0]))
    cols = person_mask[:, max(x - band, 0):min(x + band + 1, w)].any(axis=1)
    rows = np.nonzero(cols)[0]
    if len(rows) == 0:
        return target
    return np.array([target[0], float(rows.max())])


def order_pair(idx, a, b, after, direction, n):
    da = ((idx[a] - idx[after]) * direction) % n
    db = ((idx[b] - idx[after]) * direction) % n
    if da > db:
        idx[a], idx[b] = idx[b], idx[a]


def extreme_on_path(contour, i, j, direction, down, search, lowest):
    idx, pts, s = path(contour, i, j, direction)
    if s[-1] == 0:
        return None
    frac = s / s[-1]
    window = np.nonzero((frac >= search[0]) & (frac <= search[1]))[0]
    if len(window) == 0:
        return None
    depth = pts[window] @ down
    best = window[np.argmax(depth) if lowest else np.argmin(depth)]
    return int(idx[best])


def fit_to_outline(garment, person, targets, garment_mask=None, samples=SAMPLES_PER_SEGMENT, max_snap=MAX_SNAP):
    order = [GARMENT_LANDMARKS.index(n) for n in OUTLINE_ORDER]
    gm = garment.mask if garment_mask is None else garment_mask
    g_contour = outer_contour(largest_component(gm > 0.5))
    p_mask = person_shirt_mask(person.parse, person.keypoints)
    p_contour = outer_contour(p_mask)
    if g_contour is None or p_contour is None:
        return OutlineFit(False, garment.landmarks, targets, "no shirt region found in the person's parse map")

    kp = person.keypoints
    sw = np.linalg.norm(kp[KP["l_shoulder"], :2] - kp[KP["r_shoulder"], :2])
    mid_hip = (kp[KP["r_hip"], :2] + kp[KP["l_hip"], :2]) / 2
    down = mid_hip - kp[KP["neck"], :2]
    down = down / np.linalg.norm(down)

    i = {n: GARMENT_LANDMARKS.index(n) for n in GARMENT_LANDMARKS}
    guesses = targets.copy()
    for side in ("r", "l"):
        guesses[i[f"hem_{side}"]] = hem_guess(p_mask, targets[i[f"hem_{side}"]])

    g_idx, _ = snap(garment.landmarks, g_contour)
    p_idx, p_dist = snap(guesses, p_contour)
    snapped = [i[n] for n in SNAPPED]
    far = [GARMENT_LANDMARKS[k] for k in snapped if p_dist[k] > max_snap * sw]
    if far:
        return OutlineFit(False, garment.landmarks, targets, f"no shirt outline near {', '.join(far)}")

    g_dir = cyclic_direction(g_idx[order], len(g_contour))
    frame = [i[n] for n in SNAPPED if not n.startswith("sleeve")]
    p_dir = cyclic_direction(p_idx[frame], len(p_contour))
    if p_dir != 0:
        n_p = len(p_contour)
        order_pair(p_idx, i["sleeve_out_r"], i["sleeve_in_r"], i["shoulder_r"], p_dir, n_p)
        order_pair(p_idx, i["sleeve_in_l"], i["sleeve_out_l"], i["hem_l"], p_dir, n_p)
        p_dir = cyclic_direction(p_idx[snapped], n_p)
    if g_dir == 0 or p_dir == 0:
        side = "garment" if g_dir == 0 else "person"
        return OutlineFit(False, garment.landmarks, targets, f"landmarks out of order along the {side} outline")

    for side, direction in (("r", p_dir), ("l", -p_dir)):
        a = extreme_on_path(p_contour, p_idx[i[f"sleeve_in_{side}"]], p_idx[i[f"hem_{side}"]], direction, down,
                            ARMPIT_SEARCH, lowest=False)
        if a is None:
            return OutlineFit(False, garment.landmarks, targets, f"could not place armpit_{side} on the person outline")
        p_idx[i[f"armpit_{side}"]] = a
    f = extreme_on_path(p_contour, p_idx[i["neck_l"]], p_idx[i["neck_r"]], p_dir, down, NECK_FRONT_SEARCH, lowest=True)
    if f is None:
        return OutlineFit(False, garment.landmarks, targets, "could not find the person's neckline")
    p_idx[i["neck_front"]] = f
    if cyclic_direction(p_idx[order], len(p_contour)) != p_dir:
        return OutlineFit(False, garment.landmarks, targets, "armpits or neckline out of order along the person outline")

    src = [g_contour[g_idx]]
    dst = [p_contour[p_idx]]
    for a, b in zip(order, order[1:] + order[:1]):
        gs = path_samples(g_contour, g_idx[a], g_idx[b], g_dir, samples)
        ps = path_samples(p_contour, p_idx[a], p_idx[b], p_dir, samples)
        if len(gs) == len(ps) == samples:
            src.append(gs)
            dst.append(ps)
    return OutlineFit(True, np.vstack(src), np.vstack(dst), person_mask=p_mask)
