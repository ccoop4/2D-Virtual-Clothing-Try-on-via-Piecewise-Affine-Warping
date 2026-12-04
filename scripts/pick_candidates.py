import argparse
from pathlib import Path

import cv2
import numpy as np

from tryon.candidates import GROUPS, compute_stats, group_members


def tile(root, name, w=140, h=187):
    person = cv2.resize(cv2.imread(str(root / "image" / f"{name}.jpg")), (w, h))
    cloth = cv2.resize(cv2.imread(str(root / "cloth" / f"{name}.jpg")), (w, h))
    label = np.full((26, w, 3), 255, np.uint8)
    cv2.putText(label, name, (6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
    t = np.vstack([label, person, cloth])
    return cv2.copyMakeBorder(t, 3, 3, 3, 3, cv2.BORDER_CONSTANT, value=(180, 180, 180))


def contact_sheet(root, names, cols):
    tiles = [tile(root, n) for n in names]
    blank = np.full_like(tiles[0], 255)
    while len(tiles) % cols:
        tiles.append(blank)
    rows = [np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]
    return np.vstack(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/viton/test")
    ap.add_argument("--out", default="results/candidates")
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--cols", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    root = Path(args.root)
    out = Path(args.out)
    stats = compute_stats(root)
    rng = np.random.default_rng(args.seed)

    for group in GROUPS:
        in_group = group_members(stats, group, require_pose=False)
        posed = group_members(stats, group)
        pick = sorted(rng.choice(posed, min(args.n, len(posed)), replace=False).tolist())
        cv2.imwrite(str(out / f"{group}.jpg"), contact_sheet(root, pick, args.cols))
        (out / f"{group}.txt").write_text("\n".join(pick) + "\n")
        print(f"{group:5s}: {len(in_group)} in sleeve group, {len(posed)} with arms at sides, {len(pick)} on sheet -> {out / group}.jpg")


if __name__ == "__main__":
    main()
