import argparse
from pathlib import Path

import cv2
import numpy as np

from tryon.annotation import hint
from tryon.data import GARMENT_LANDMARKS, SLEEVE_TYPES, annotation_path, read_image, write_annotation
from tryon.fit import neckline_curve

HEADER = 70
WINDOW = "annotate garment"


def render(base, points, scale, sleeve):
    h, w = base.shape[:2]
    canvas = np.full((h + HEADER, w, 3), 255, np.uint8)
    canvas[HEADER:] = base
    named = dict(zip(GARMENT_LANDMARKS, np.array(points, dtype=float).reshape(-1, 2)))
    if all(k in named for k in ("neck_r", "neck_front", "neck_l")):
        curve = neckline_curve(named["neck_r"], named["neck_front"], named["neck_l"]) * scale + [0, HEADER]
        cv2.polylines(canvas, [np.round(curve).astype(np.int32)], False, (255, 0, 255), 2, cv2.LINE_AA)
    for i, (x, y) in enumerate(points):
        p = (int(round(x * scale)), int(round(y * scale)) + HEADER)
        cv2.circle(canvas, p, 5, (0, 0, 255), -1)
        cv2.putText(canvas, GARMENT_LANDMARKS[i], (p[0] + 6, p[1] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1)
    if len(points) < len(GARMENT_LANDMARKS):
        line1 = f"{len(points) + 1}/{len(GARMENT_LANDMARKS)}  " + hint(GARMENT_LANDMARKS[len(points)], sleeve)
    else:
        line1 = "All points placed. Press s to save."
    cv2.putText(canvas, line1, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1)
    cv2.putText(canvas, "click = place   u = undo   s = save   q = quit", (10, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (90, 90, 90), 1)
    return canvas


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/viton/test")
    ap.add_argument("--cloth", required=True)
    ap.add_argument("--sleeve", required=True, choices=SLEEVE_TYPES)
    ap.add_argument("--annotations", default="data/annotations")
    ap.add_argument("--scale", type=float, default=0.85)
    args = ap.parse_args()

    root = Path(args.root)
    image = read_image(root / "cloth" / f"{args.cloth}.jpg")
    mask = cv2.imread(str(root / "cloth-mask" / f"{args.cloth}.jpg"), cv2.IMREAD_GRAYSCALE)
    h, w = image.shape[:2]
    base = cv2.resize(image, (int(w * args.scale), int(h * args.scale)), interpolation=cv2.INTER_AREA)
    if mask is not None:
        small = cv2.resize(mask, (base.shape[1], base.shape[0]), interpolation=cv2.INTER_NEAREST)
        contours, _ = cv2.findContours((small >= 128).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(base, contours, -1, (255, 160, 0), 1)

    out_path = annotation_path(args.annotations, args.cloth)
    if out_path.exists():
        print(f"{out_path} exists and will be overwritten if you save")

    points = []

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and y >= HEADER and len(points) < len(GARMENT_LANDMARKS):
            points.append((x / args.scale, (y - HEADER) / args.scale))

    cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(WINDOW, on_mouse)
    while True:
        cv2.imshow(WINDOW, render(base, points, args.scale, args.sleeve))
        key = cv2.waitKey(20) & 0xFF
        if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1 or key == ord("q"):
            print("quit without saving")
            break
        if key == ord("u") and points:
            points.pop()
        if key == ord("s") and len(points) == len(GARMENT_LANDMARKS):
            write_annotation(out_path, args.cloth, args.sleeve, (w, h), points)
            print(f"saved {out_path}")
            break
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
