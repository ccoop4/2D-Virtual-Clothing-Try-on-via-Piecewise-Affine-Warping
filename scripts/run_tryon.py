import argparse
from pathlib import Path

import cv2

from tryon.data import load_garment, load_person
from tryon.debug import debug_panel
from tryon.pipeline import try_on


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/viton/test", help="folder with the person's image/, openpose_json/, image-parse-v3/")
    ap.add_argument("--cloth-root", default="data/viton/test", help="folder with cloth/ and cloth-mask/")
    ap.add_argument("--annotations", default="data/annotations")
    ap.add_argument("--person", required=True)
    ap.add_argument("--cloth", required=True)
    ap.add_argument("--out", default="results/tryon")
    ap.add_argument("--debug", action="store_true")
    ap.add_argument("--no-fit", action="store_true", help="place the shirt from keypoints only")
    args = ap.parse_args()

    person = load_person(args.root, args.person)
    garment = load_garment(args.cloth_root, args.cloth, args.annotations)
    result = try_on(person, garment, fit_outline=not args.no_fit)
    print(result.note)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stem = f"{args.person}__{args.cloth}"
    cv2.imwrite(str(out / f"{stem}.png"), result.output)
    print(f"wrote {out / stem}.png")
    if len(result.flipped) and not result.fitted:
        print(f"warning: {len(result.flipped)} triangle(s) flipped; check the targets")
    if args.debug:
        cv2.imwrite(str(out / f"{stem}_debug.jpg"), debug_panel(person, garment, result))
        print(f"wrote {out / stem}_debug.jpg")


if __name__ == "__main__":
    main()
