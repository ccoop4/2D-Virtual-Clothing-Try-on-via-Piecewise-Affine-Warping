import json
from pathlib import Path

import numpy as np

from .data import KP, LEFT_ARM, RIGHT_ARM, UPPER_CLOTHES, read_keypoints, read_parse

GROUPS = {
    "long": (0.0, 0.10),
    "short": (0.22, 0.36),
}


def arm_fraction(parse):
    arm = np.isin(parse, [LEFT_ARM, RIGHT_ARM]).sum()
    upper = (parse == UPPER_CLOTHES).sum()
    return float(arm / max(arm + upper, 1))


def arms_at_sides(kps):
    need = ["neck", "r_shoulder", "l_shoulder", "r_elbow", "l_elbow", "r_wrist", "l_wrist", "r_hip", "l_hip"]
    if any(kps[KP[k], 2] <= 0 for k in need):
        return False
    x = lambda k: kps[KP[k], 0]
    y = lambda k: kps[KP[k], 1]
    sw = x("l_shoulder") - x("r_shoulder")
    if sw <= 0:
        return False
    tol = 0.1 * sw
    ok_r = (y("r_elbow") > y("r_shoulder") and y("r_wrist") > y("r_elbow")
            and x("r_wrist") <= x("r_hip") and x("r_elbow") <= x("r_shoulder") + tol)
    ok_l = (y("l_elbow") > y("l_shoulder") and y("l_wrist") > y("l_elbow")
            and x("l_wrist") >= x("l_hip") and x("l_elbow") >= x("l_shoulder") - tol)
    return bool(ok_r and ok_l)


def default_cache(root):
    slug = "_".join(Path(root).resolve().parts[-2:])
    return Path("results/candidates") / f"stats_{slug}.json"


def compute_stats(root, cache=None):
    root = Path(root)
    cache = Path(cache) if cache else default_cache(root)
    if cache.exists():
        return json.loads(cache.read_text())
    stats = {}
    for p in sorted((root / "image-parse-v3").iterdir()):
        name = p.stem
        kps = read_keypoints(root / "openpose_json" / f"{name}_keypoints.json")
        stats[name] = {"arm_fraction": arm_fraction(read_parse(p)), "arms_at_sides": arms_at_sides(kps)}
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(stats))
    return stats


def group_members(stats, group, require_pose=True):
    lo, hi = GROUPS[group]
    return sorted(
        n for n, s in stats.items()
        if lo <= s["arm_fraction"] < hi and (s["arms_at_sides"] or not require_pose)
    )
