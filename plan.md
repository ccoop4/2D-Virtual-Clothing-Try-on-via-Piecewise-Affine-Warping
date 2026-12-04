# Plan: barebones 2D virtual try-on (proof of concept)

## Goal

Produce one end-to-end result: take a person and a T-shirt from VITON-HD and output an image of that person wearing the shirt, using piecewise-affine warping with the arms kept in front. Then repeat it for a person photo run through MediaPipe, with no changes to the core code.

## Scope

**In the proof of concept**

- People and T-shirts from the VITON-HD test split
- Test pairs with matching sleeve types only: short-sleeve shirts onto people wearing short sleeves, and long-sleeve shirts onto people wearing long sleeves
- 13 garment landmarks per shirt, clicked by hand
- Body target points computed from the dataset's OpenPose keypoints with fixed ratios
- Our own piecewise-affine warp (SciPy Delaunay + OpenCV per-triangle affine)
- Arm, face and hair occlusion from the dataset's parse map
- Feathered alpha blending
- A separate MediaPipe converter that writes files in the dataset's format

**Left for later**

- Removing the person's original shirt where the new one doesn't cover it
- Other blending methods (Poisson, etc.)
- The VLM judge and batch evaluation
- Mixed sleeve types (e.g. a short-sleeve shirt on someone wearing long sleeves). This would need `image-densepose` to find the arms under the sleeves (see the note at the end).
- Side poses, arms crossing the torso
- Automatic garment landmark detection

## Design rule: the dataset format is the interface

The core pipeline reads a folder laid out like VITON-HD's test split. It can't tell whether the files came from the dataset or from MediaPipe. The core never imports `mediapipe`, and the converter never imports the core. The only link between them is the files on disk.

A person `<name>` under a root folder `<root>`:

| File | Contents |
|---|---|
| `<root>/image/<name>.jpg` | RGB photo, 768×1024 |
| `<root>/openpose_json/<name>_keypoints.json` | `people[0].pose_keypoints_2d`: 25 × (x, y, confidence), OpenPose BODY_25 order, pixel coordinates |
| `<root>/image-parse-v3/<name>.png` | Palette PNG; each pixel value is a body-part label |

A garment `<name>`:

| File | Contents |
|---|---|
| `<root>/cloth/<name>.jpg` | Front view of the shirt |
| `<root>/cloth-mask/<name>.jpg` | Shirt mask (thresholded at 128) |
| `data/annotations/<name>.json` | Our 13 hand-clicked landmarks |

Parse labels, confirmed in Step 2. The test images use only the IDs below. The core uses all of them except 9 and 10, and the MediaPipe converter writes only those (plus 0 for everything else).

| Label | ID |
|---|---|
| background | 0 |
| hair | 2 |
| upper clothes | 5 |
| pants / bottom | 9 |
| neck | 10 |
| face | 13 |
| left arm (wearer's left, image right) | 14 |
| right arm (wearer's right, image left) | 15 |

Other facts confirmed in Step 2:

- **Sizes:** the photo, cloth, cloth mask and parse map are all 768×1024.
- **Keypoints:** pixel coordinates at full resolution. Knees, ankles and feet often have confidence 0, but the upper body is always present.
- **Arm labels:** labels 14 and 15 cover only visible skin. A sleeved arm is labeled 5 (upper clothes), so for long-sleeve people the arm masks are just the hands.
- **Cloth mask:** a JPEG with about 80 gray levels, so thresholding is required.
- **Shirt types:** many shirts and people in the test split are long-sleeve, so short-sleeve examples have to be picked deliberately.

## Environments

| Env | Python | Packages | Used by |
|---|---|---|---|
| `tryon` | 3.12 | numpy, scipy, opencv-python, pillow | core package and scripts (`pip install -e .`) |
| `tryon-mp` | 3.12 | mediapipe, opencv-python, numpy, pillow | `mediapipe_converter/` only |

MediaPipe gets its own environment because it pins its own versions of NumPy and protobuf. The existing `dev` env (Python 3.13) stays untouched.

## Repo layout

```
.
├── README.md
├── plan.md
├── pyproject.toml
├── requirements.txt
├── .gitignore
├── data/
│   ├── README.md
│   ├── viton/                  gitignored; Kaggle dataset unzipped here
│   ├── custom/                 gitignored; written by mediapipe_converter, same subfolders as viton/test
│   └── annotations/            committed; <cloth_name>.json
├── src/tryon/
│   ├── __init__.py
│   ├── data.py                 load_person, load_garment, label IDs
│   ├── landmarks.py            garment landmark names, body_targets
│   ├── warp.py                 piecewise_affine_warp
│   ├── composite.py            occlusion + blending
│   ├── fit.py                  fit the garment outline onto the person's shirt outline
│   ├── pipeline.py             try_on(person, garment), shared by the run scripts and the app
│   ├── candidates.py           sleeve-type groups and the arms-at-sides filter
│   ├── annotation.py           landmark hints shown while annotating
│   ├── stages.py               renders each intermediate stage for the app's Ablation tab
│   └── debug.py                drawing helpers for debug panels
├── tests/
│   └── test_warp.py            identity warp, affine match, flip detection, target sanity
├── scripts/
│   ├── inspect_dataset.py
│   ├── pick_candidates.py
│   ├── annotate_garment.py
│   ├── run_tryon.py
│   ├── run_grid.py
│   └── app.py                  local Gradio front end: try-on with live ratio sliders, ablation (component switches + stage viewer), browser annotation, contact sheets
├── mediapipe_converter/
│   ├── README.md
│   ├── requirements.txt
│   ├── download_models.py
│   ├── convert.py
│   ├── compare_to_dataset.py
│   └── models/                 gitignored
└── results/                    gitignored
```

## Steps

### Step 0: Scaffold

1. Create `pyproject.toml` (package `tryon` under `src/`), `requirements.txt`, `.gitignore`, `data/README.md`, and empty modules.
2. `.gitignore`: `data/viton/`, `data/custom/`, `results/`, `mediapipe_converter/models/`, `__pycache__/`, `*.egg-info/`, `.ipynb_checkpoints/`.
3. Create the `tryon` conda env and run `pip install -e .`.

**Done when:** `python -c "import tryon"` works in `tryon`.

### Step 1: Get the dataset (you)

Download https://www.kaggle.com/datasets/marquis03/high-resolution-viton-zalando-dataset (this needs your Kaggle login). Unzip it into `data/viton/` so that `data/viton/test/image/` exists. The proof of concept uses only the test split, so you can delete the train split to save space.

Alternatively, put a Kaggle API token in `~/.kaggle/kaggle.json` and I'll download it with the `kaggle` CLI.

### Step 2: Confirm the format (`scripts/inspect_dataset.py`)

For 5 test people:

1. Check that the subfolder names and file naming match the tables above.
2. Check the image sizes (expected: 768×1024 for the photo, parse map and cloth).
3. Check the JSON keys, that each person has 75 numbers, and that the coordinates are pixels at full resolution (max x ≤ 768).
4. Print `np.unique` of each parse map. Check that label 14 sits on the same side of the image as keypoint 5 (left shoulder), which confirms 14 is the person's left arm.
5. Save overlays (keypoints drawn on the photo, parse map colorized) to `results/inspect/`.

**Done when:** the overlays line up. If anything differs from the tables above, I fix the tables here before continuing. **Stop for your review.**

### Step 3: Loaders (`src/tryon/data.py`)

- `load_person(root, name)` returns the image (H×W×3 uint8), keypoints (25×3 float) and parse map (H×W uint8, read with PIL so the label IDs are kept).
- `load_garment(root, name, annotations_dir)` returns the image, the mask (H×W float 0/1) and the landmarks (13×2 float, in the fixed order below).
- Label ID constants.
- If a required keypoint (neck, shoulders, elbows, hips) has confidence 0, it raises a clear error.

### Step 4a: Pick test shirts and people (`scripts/pick_candidates.py`)

In VITON-HD, cloth `X` is the shirt person `X` is wearing. So the person's parse map tells us the sleeve type of both. The script classifies each name by its arm-skin fraction, `(label 14 + 15) / (label 5 + 14 + 15)`:

| Fraction | Group | Count in test split |
|---|---|---|
| < 0.10 | long sleeve (only the hands are bare) | 483 |
| 0.22–0.36 | short sleeve | 695 |
| anything else | skipped (sleeveless, unclear, or parse errors) | |

A spot check showed the long group is clean, but the short group also contains some sleeveless tops and bodysuits. So the script only narrows the field. It also drops people whose keypoints show bent arms: wrists inside the hips, or elbows more than 0.1·sw inside the shoulders. It writes `results/candidates/long.jpg` and `results/candidates/short.jpg`, each showing about 40 numbered person/shirt pairs.

**You:** from each sheet, pick 3 plain shirts and 3 people facing the camera with their arms at their sides. The shirts and people don't need to come from the same pair.

### Step 4b: Garment landmark annotation (`scripts/annotate_garment.py`)

Paired landmarks are named by the wearer's side. On a front view, the wearer's right is on the image's left. Short- and long-sleeve shirts use the same 13 names. Only where the sleeve opening is differs.

| Name | Where |
|---|---|
| `neck_r`, `neck_l` | where the neckline meets the shoulder seam |
| `neck_front` | lowest point of the front neckline, at the center |
| `shoulder_r`, `shoulder_l` | outer end of the shoulder seam |
| `sleeve_out_r`, `sleeve_out_l` | upper/outer corner of the sleeve opening (the cuff on long sleeves) |
| `sleeve_in_r`, `sleeve_in_l` | lower/inner corner of the sleeve opening (the cuff on long sleeves) |
| `armpit_r`, `armpit_l` | where the sleeve meets the side seam |
| `hem_r`, `hem_l` | bottom corners of the shirt |

How the tool works:

- Run it as `python scripts/annotate_garment.py --cloth <name> --sleeve short|long`.
- It opens an OpenCV window (this works through WSLg) showing the shirt and the name of the next point.
- Left click places a point, `u` undoes, `s` saves once all 13 are placed, and `q` quits.
- It writes `data/annotations/<name>.json`:

```json
{"cloth": "<name>.jpg", "sleeve": "short", "size": [768, 1024], "points": {"neck_r": [x, y], "...": [x, y]}}
```

**Neck opening cut.** In a front-view product photo, the neck opening shows the inside of the back panel (inside collar, label). Warping would stretch that onto the person's chest. A quadratic curve through `neck_r` → `neck_front` → `neck_l` traces the front neckline. Everything above it, between the two neck points, is removed from the cloth mask before warping (`cut_neck_opening` in `fit.py`). Both annotation tools draw this curve in pink once the three neck points are placed. The curve is smooth, so on a deep V-neck it cuts slightly off the true V.

**You:** annotate the 6 shirts from Step 4a (about 1 minute each). The Annotate tab in `scripts/app.py` does the same job in the browser.

### Step 5: Body targets (`src/tryon/landmarks.py`)

`body_targets(keypoints, garment_landmarks, sleeve)` returns 13 target points in the same order as the garment landmarks. It uses these BODY_25 keypoints: neck 1, right/left shoulder 2/5, right/left elbow 3/6, right/left wrist 4/7, right/left hip 9/12.

- `sw` = shoulder width
- `tl` = torso length (neck to mid-hip)

All ratios live in one `RATIOS` dict. The values below came from a first test on one temporary annotation (shirt 04639_00 on people 04639_00 and 12215_00) and get tuned further in Step 8.

| Garment point | Body target |
|---|---|
| `shoulder_r/l` | shoulder keypoint pushed outward 0.20·sw and up 0.06·tl |
| `neck_r/l` | neck + 0.30·(shoulder − neck), raised by 0.12·tl |
| `neck_front` | neck keypoint moved down 0.05·tl |
| `armpit_r/l` | shoulder keypoint pushed outward 0.05·sw and down 0.28·tl |
| `hem_r/l` | hip keypoint pushed outward 0.10·sw and down 0.10·tl |
| `sleeve_out_r/l` (short) | shoulder target + L_out · direction |
| `sleeve_in_r/l` (short) | armpit target + L_in · direction |
| `sleeve_out_r/l`, `sleeve_in_r/l` (long) | wrist keypoint, offset ±0.08·sw perpendicular to the forearm |

For short sleeves:
- **`direction`** follows the upper arm (shoulder → elbow), but is kept at least 8° outward from the torso's downward axis.
- **`L_out` and `L_in`** are the shirt's own sleeve edge lengths (shoulder → sleeve_out and armpit → sleeve_in), divided by its shoulder width and multiplied by the body's target shoulder width. Each shirt therefore keeps its own sleeve length.

The first version (a fixed point partway down the upper arm, offset to both sides) put `sleeve_in` closer to the body's center than `armpit` whenever the arms hung down. That folded the mesh.

Long sleeves have no elbow landmark, so each sleeve is warped as one straight piece from shoulder to cuff. That's fine for arms hanging fairly straight. If bent arms look wrong, the fix is adding `elbow_out`/`elbow_in` points halfway along each sleeve edge, targeted at the elbow keypoint.

### Step 5b: Fit to the person's shirt outline (`src/tryon/fit.py`)

The keypoint targets alone gave a stiff trapezoid that ignored the person's shape and left their old shirt showing. Since test pairs have matching sleeve types, the person's current shirt (parse label 5) is a good template for the new one:

1. **Person outline:** the outer edge of label 5, plus hair below the neck between the shoulders, after a small morphological close. Only the largest connected piece is kept.
2. **Snap:** each keypoint target, except the armpits and `neck_front`, snaps to the nearest point on that outline.
   - The hem guesses are first moved to the bottom of the person's shirt directly above each hip, because many shirts are tucked in or end at the waist.
   - Each landmark must be within 0.6·sw of the outline.
   - The snapped points must keep the garment's order around the outline. If the two sleeve-opening points on a side come out swapped (common when the arms hang close to the body), they're put back in order.
3. **Armpits:** these are placed rather than snapped, at the highest outline point between 5% and 60% of the way from `sleeve_in` to `hem`. With arms pressed to the body, the sleeve and torso merge, so there's no armpit corner to snap to.
4. **`neck_front`:** placed at the lowest point of the person's neckline, between 10% and 90% of the way from `neck_l` to `neck_r`.
5. **Edge points:** 6 more matched points go along every outline edge between neighboring landmarks, including the neckline. The garment's outline is taken after the neck opening cut, so its neckline edge is the front neckline curve. That gives about 90 point pairs. The new shirt therefore takes on the old shirt's silhouette and neckline shape, and no gap or old collar shows.
6. **Triangles:** Delaunay on these points, keeping triangles whose center lies on the garment, and no image-corner points. Folded triangles (mostly in the compressed under-sleeve) are drawn first so their neighbors paint over them.
7. **Trim:** the warped garment is trimmed to the person's shirt region plus a 7-pixel margin.
8. **Fallback:** if any check fails, the app falls back to the keypoint-only targets and says why (the app has a checkbox for this, and the scripts have `--no-fit`). On the 40 short-sleeve candidates with the temporary shirt 04639_00, 38 fit and 2 fall back.

### Step 6: Piecewise-affine warp (`src/tryon/warp.py`)

`piecewise_affine_warp(src_img, src_pts, dst_pts, out_size)` returns the warped image.

1. Add the 4 corners of the garment image to `src_pts`. Their targets come from one least-squares affine fit of the 13 correspondences (`numpy.linalg.lstsq`), so the whole garment image stays covered.
2. Triangulate the source points with Delaunay (`scipy.spatial.Delaunay`). The destination uses the same triangles.
3. For each triangle, compute `M = cv2.getAffineTransform(src_tri, dst_tri)`, warp the source with `cv2.warpAffine` to `out_size`, and copy the pixels inside the destination triangle (`cv2.fillConvexPoly` mask) into the output.
4. Run this on both the cloth image and the cloth mask (the mask becomes a float alpha).
5. Count destination triangles whose orientation flips compared with the source, and print a warning if any do. A flip means the targets are bad.

**Done when:**

- Warping a shirt onto its own landmarks gives back the original image (identity test).
- A debug image shows the triangles on both the shirt and the person.

### Step 7: Occlusion and composite (`src/tryon/composite.py`)

1. `alpha` = warped mask, with the edge feathered by a small Gaussian blur.
2. Set `alpha` to 0 where the parse map is hair, face, neck, left arm or right arm, so those stay in front of the shirt. The neck was added because the product photos show the inside back of the collar, which otherwise covers the neck.
3. `out = person·(1 − alpha) + warped_cloth·alpha`.

This simple rule works because the sleeve types match:
- **Short → short:** the arm labels cover the bare forearms, so they stay in front of the shirt.
- **Long → long:** the arm labels cover only the hands. The new sleeves cover the arms where the old sleeves were.

### Step 8: Run it (`scripts/run_tryon.py`, `scripts/run_grid.py`)

1. `python scripts/run_tryon.py --root data/viton/test --person <name> --cloth <name> --debug` (`--cloth-root` defaults to `data/viton/test`, so `--root data/custom` works for custom photos) writes `results/tryon/<person>__<cloth>.png`. With `--debug` it also writes a panel showing the keypoints and targets, the triangulated shirt, the warped shirt, the alpha and the final image.
2. `run_grid.py` writes two review images, `results/grid_short.jpg` and `results/grid_long.jpg`. Each puts the 3 people × 3 shirts of one sleeve type from Step 4a into one image.
3. Get the short-sleeve grid right first, then the long-sleeve grid.
4. Tune `RATIOS` until both grids look right.

**Proof-of-concept milestone 1. Stop for your review of the grids.**

### Step 9: MediaPipe converter (`mediapipe_converter/`, `tryon-mp` env)

1. Create the `tryon-mp` env from `mediapipe_converter/requirements.txt`.
2. `download_models.py` saves `pose_landmarker_heavy.task` and `selfie_multiclass_256x256.tflite` into `mediapipe_converter/models/`. The URLs are listed in `mediapipe_converter/README.md`.
3. `convert.py --input <photos dir> --out data/custom` does the following for each photo:
   1. Resize to fit 768×1024 keeping the aspect ratio, pad with white, and save as `custom/image/<name>.jpg`.
   2. Run PoseLandmarker in image mode to get 33 landmarks. Convert them to BODY_25 using the table below, with confidence = visibility and points that have no source written as 0, 0, 0. Save as `custom/openpose_json/<name>_keypoints.json` with the same JSON structure as the dataset.
   3. Run ImageSegmenter (multiclass selfie) to get hair / face-skin / body-skin / clothes. Map them as follows:
      - hair → 2, face-skin → 13
      - clothes → 5 above the hip line, 0 below it
      - body-skin → 14 or 15 if it's nearest the left or right arm line (shoulder–elbow–wrist), otherwise 0
      - Save as a palette PNG using the dataset's palette: `custom/image-parse-v3/<name>.png`.
4. `compare_to_dataset.py` runs the converter on 5 dataset photos. It reports the pixel error per keypoint (shoulders, elbows, hips) against the dataset JSON and the arm-mask IoU against the dataset parse map. Any systematic offset (e.g. MediaPipe shoulders sitting higher) is corrected in the converter, not the core.

MediaPipe → BODY_25:

| BODY_25 | MediaPipe | BODY_25 | MediaPipe |
|---|---|---|---|
| 0 nose | 0 | 13 LKnee | 25 |
| 1 neck | midpoint of 11, 12 | 14 LAnkle | 27 |
| 2 RShoulder | 12 | 15 REye | 5 |
| 3 RElbow | 14 | 16 LEye | 2 |
| 4 RWrist | 16 | 17 REar | 8 |
| 5 LShoulder | 11 | 18 LEar | 7 |
| 6 LElbow | 13 | 19 LBigToe | 31 |
| 7 LWrist | 15 | 20 LSmallToe | none |
| 8 MidHip | midpoint of 23, 24 | 21 LHeel | 29 |
| 9 RHip | 24 | 22 RBigToe | 32 |
| 10 RKnee | 26 | 23 RSmallToe | none |
| 11 RAnkle | 28 | 24 RHeel | 30 |
| 12 LHip | 23 | | |

**Done when:** `run_tryon.py --root data/custom ...` runs unchanged and the result looks comparable to the dataset results. Each custom photo is paired only with shirts of the same sleeve type as what the person is wearing. **Proof-of-concept milestone 2.**

## What you need to do

1. Download the dataset (Step 1). **Done.**
2. Pick 3 shirts and 3 people of each sleeve type from the contact sheets (Step 4a).
3. Click 13 points on each of the 6 shirts (Step 4b).
4. Provide 1–3 photos of people facing the camera with arms at their sides (Step 9).
5. Review at the three stop points: after Steps 2 (done), 8 and 9.

## Defaults I picked (tell me if you want otherwise)

- New conda envs (`tryon`, `tryon-mp`) instead of reusing `dev`.
- Test split only.
- I don't commit; you review and commit each step.

## Note for later: DensePose for mixed sleeve types

`image-densepose/<name>.jpg` is a color-coded image of the DensePose body parts. The colors come from OpenCV's PARULA colormap. To decode a pixel, find the nearest PARULA index `v` and compute part = `round(v · 24 / 255)`. Treat black as background.

| Parts | Meaning |
|---|---|
| 2 | torso front |
| 3 / 4 | right / left hand |
| 16, 18, 20, 22 | right upper and lower arm |
| 15, 17, 19, 21 | left upper and lower arm |
| 23 / 24 | head |

Unlike the parse map, these parts cover the arms under sleeves (checked on 00006_00 and 00008_00). Mixed sleeve types would also need layered compositing:

1. Shirt body, kept behind the DensePose arms.
2. Sleeves, drawn over the arms.
3. Hands, face and hair on top.

Even then, old sleeve fabric would still show on forearms that the new shirt leaves bare.
