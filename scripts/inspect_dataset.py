import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

FOLDERS = ["image", "cloth", "cloth-mask", "openpose_json", "image-parse-v3"]


def person_files(root, name):
    return {
        "image": root / "image" / f"{name}.jpg",
        "cloth": root / "cloth" / f"{name}.jpg",
        "cloth-mask": root / "cloth-mask" / f"{name}.jpg",
        "openpose_json": root / "openpose_json" / f"{name}_keypoints.json",
        "image-parse-v3": root / "image-parse-v3" / f"{name}.png",
    }


def label_centroid_x(parse, label):
    ys, xs = np.nonzero(parse == label)
    return float(xs.mean()) if len(xs) else None


def draw_keypoints(img, kps):
    out = img.copy()
    for i, (x, y, c) in enumerate(kps):
        if c <= 0:
            continue
        p = (int(round(x)), int(round(y)))
        cv2.circle(out, p, 6, (0, 0, 255), -1)
        cv2.putText(out, str(i), (p[0] + 7, p[1] - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/viton/test")
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--out", default="results/inspect")
    args = ap.parse_args()

    root = Path(args.root)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    for f in FOLDERS:
        d = root / f
        print(f"{f:16s} exists={d.is_dir()} files={len(list(d.iterdir())) if d.is_dir() else 0}")

    names = sorted(p.stem for p in (root / "image").iterdir())[: args.n]
    all_labels = set()

    for name in names:
        files = person_files(root, name)
        missing = [k for k, p in files.items() if not p.exists()]
        if missing:
            print(f"\n{name}: MISSING {missing}")
            continue

        img = cv2.imread(str(files["image"]))
        cloth = cv2.imread(str(files["cloth"]))
        mask = cv2.imread(str(files["cloth-mask"]), cv2.IMREAD_GRAYSCALE)
        parse_pil = Image.open(files["image-parse-v3"])
        parse = np.array(parse_pil)
        meta = json.loads(files["openpose_json"].read_text())
        flat = meta["people"][0]["pose_keypoints_2d"]
        kps = np.array(flat, dtype=float).reshape(-1, 3)

        labels = sorted(np.unique(parse).tolist())
        all_labels.update(labels)
        mask_vals = np.unique(mask)

        print(f"\n{name}")
        print(f"  image {img.shape[1]}x{img.shape[0]}  cloth {cloth.shape[1]}x{cloth.shape[0]}  "
              f"mask {mask.shape[1]}x{mask.shape[0]}  parse {parse.shape[1]}x{parse.shape[0]} mode={parse_pil.mode}")
        print(f"  json top-level keys {list(meta.keys())}  people={len(meta['people'])}  "
              f"person keys {list(meta['people'][0].keys())}")
        print(f"  keypoint values {len(flat)}  max x {kps[:, 0].max():.1f}  max y {kps[:, 1].max():.1f}  "
              f"zero-conf {[i for i in range(len(kps)) if kps[i, 2] <= 0]}")
        print(f"  parse labels {labels}")
        print(f"  cloth-mask: {len(mask_vals)} distinct values, min {mask_vals.min()} max {mask_vals.max()}")
        print(f"  label 14 centroid x {label_centroid_x(parse, 14)}  vs LShoulder(5) x {kps[5, 0]:.1f}")
        print(f"  label 15 centroid x {label_centroid_x(parse, 15)}  vs RShoulder(2) x {kps[2, 0]:.1f}")

        parse_rgb = cv2.cvtColor(np.array(parse_pil.convert("RGB")), cv2.COLOR_RGB2BGR)
        parse_rgb = cv2.resize(parse_rgb, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
        blend = cv2.addWeighted(img, 0.4, parse_rgb, 0.6, 0)
        for lab, txt in [(14, "14"), (15, "15")]:
            cx = label_centroid_x(parse, lab)
            if cx is not None:
                ys = np.nonzero(parse == lab)[0]
                cv2.putText(blend, txt, (int(cx), int(ys.mean())), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3)
        panel = np.hstack([
            draw_keypoints(img, kps),
            blend,
            cv2.resize(cloth, (img.shape[1], img.shape[0])),
            cv2.cvtColor(cv2.resize(mask, (img.shape[1], img.shape[0])), cv2.COLOR_GRAY2BGR),
        ])
        cv2.imwrite(str(out / f"{name}.jpg"), panel)

    print(f"\nall parse labels seen: {sorted(all_labels)}")
    print(f"overlays written to {out}/")


if __name__ == "__main__":
    main()
