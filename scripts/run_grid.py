import argparse
from pathlib import Path

import cv2
import numpy as np

from tryon.data import load_garment, load_person
from tryon.pipeline import try_on


def cell(img, w, h):
    return cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)


def error_cell(text, w, h):
    c = np.full((h, w, 3), 255, np.uint8)
    cv2.line(c, (0, 0), (w, h), (0, 0, 255), 2)
    cv2.line(c, (w, 0), (0, h), (0, 0, 255), 2)
    cv2.putText(c, text[:40], (5, h // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1)
    return c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/viton/test")
    ap.add_argument("--cloth-root", default="data/viton/test")
    ap.add_argument("--annotations", default="data/annotations")
    ap.add_argument("--people", nargs="+", required=True)
    ap.add_argument("--cloths", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--width", type=int, default=300)
    ap.add_argument("--no-fit", action="store_true", help="place the shirt from keypoints only")
    args = ap.parse_args()

    w = args.width
    h = int(w * 1024 / 768)
    people = {n: load_person(args.root, n) for n in args.people}
    garments = {n: load_garment(args.cloth_root, n, args.annotations) for n in args.cloths}

    header = [np.full((h, w, 3), 255, np.uint8)] + [cell(g.image, w, h) for g in garments.values()]
    rows = [np.hstack(header)]
    for pn, person in people.items():
        row = [cell(person.image, w, h)]
        for gn, garment in garments.items():
            try:
                result = try_on(person, garment, fit_outline=not args.no_fit)
                c = cell(result.output, w, h)
                if not args.no_fit and not result.fitted:
                    cv2.putText(c, "keypoint fallback", (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
                    print(f"{pn} x {gn}: {result.note}")
            except ValueError as e:
                c = error_cell(str(e), w, h)
                print(f"{pn} x {gn}: {e}")
            row.append(c)
        rows.append(np.hstack(row))

    grid = np.vstack(rows)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(args.out, grid)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
