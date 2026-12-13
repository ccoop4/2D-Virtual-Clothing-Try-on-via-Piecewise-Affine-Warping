# 2D-Virtual-Clothing-Try-on-via-Piecewise-Affine-Warping
 What if we could make online shopping way more effective and convenient than ever before? By having a virtual clothing try-on, users would be able to visualize clothes on themselves without actually having to physically wear them.We read VICO-DR: A Collaborative Virtual Dressing Room for Image Consulting for inspiration on this project.

## Run with `archive-2`

Use Python 3.9 or newer and keep the extracted dataset under `archive-2/`. The program reads VITON-HD's `train` and `test` directories. No training or GPU is required.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python main.py --compare
```

The default reconstructs the long-sleeve outfit from `archive-2/test/image/05006_00.jpg` using the same-ID garment. The `annotations/` directory includes both long- and short-sleeve garments used in the showcase.

```sh
python main.py --person 12562_00.jpg
python main.py --person 12562_00.jpg --garment 14651_00.jpg --compare
```

Outputs go to `results/` by default. Each pair has labeled pose and garment meshes, warped garment and mask, occlusion and composite masks, final output, and pixel landmarks with confidence scores. The [exploration notebook](notebooks/01_dataset_exploration.ipynb) shows the intermediate steps and a checkerboard translation check. Install `jupyterlab` into the same environment to open the notebook.

## Annotate another garment

```sh
python main.py --split test --garment YOUR_GARMENT.jpg --annotate short
```

Use `long` for long sleeves. A Matplotlib window prompts for each control point. For the front-facing catalog garment, anatomical right is on the left side of the image. At the elbow and cuff, click the exterior edge toward the outside of the garment for **outer** and the edge facing the torso for **inner**. The tool stores the annotation under `annotations/` by garment stem. The schema assumes a front-facing top with two visible sleeves.

## MediaPipe pose

The default uses the supplied OpenPose JSON. To run the [MediaPipe Pose Landmarker](https://developers.google.com/edge/mediapipe/solutions/vision/pose_landmarker) on the original person photo and compare both pose backends, run

```sh
python -m pip install mediapipe
mkdir -p models
curl -fL https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task -o models/pose_landmarker_lite.task
python main.py --pose mediapipe --model models/pose_landmarker_lite.task --compare
```

## Evaluation

`--compare` varies warp, occlusion, blending, landmark mapping, and pose source one factor at a time. Use `--batch pairs.txt` to evaluate multiple combinations. Each line takes a person filename and a garment filename separated by whitespace. To build the proposed five-by-five experiment, annotate five garments, then list all 25 combinations of their corresponding person and garment filenames. Repeat the same filename in both columns for paired reconstruction. The dataset's supplied pair lists can also be passed after annotating the garments they reference.

`metrics.csv` records runtime, mesh coverage, and old-garment exposure. For same-ID pairs it also records garment-mask IoU and SSIM averaged over the original upper-clothing region. Pose disagreement is measured in pixels over landmarks with adequate confidence from both estimators. The [VITON-HD label mapping](https://github.com/shadow2496/VITON-HD/blob/main/datasets.py) defines the upper-clothing and arm classes.

The default composites over the original photo, so the original garment can show through wherever the warped mask leaves it uncovered. `--base agnostic` uses the dataset's clothing-removed image, which can leave gray areas in uncovered regions. Start with similarly shaped tops for visual comparisons.

If the supplied garment mask drops most of the fabric, the pipeline can reconstruct a coarse silhouette from the annotation. Inspect `source_mask.png` and the `source_mask_repaired` CSV column. For compatible short-sleeve transfers, the adaptive piecewise variant also writes `silhouette_preview.png`, which fits the catalog texture directly to the original top's parsing silhouette. `result.png` and the evaluation metrics use the regular warp, so the preview is excluded from the alignment comparison.

## Browse results in the gallery

```sh
python3 gallery.py
```

Open <http://127.0.0.1:8765> in your browser. Pick a person and garment pair, then switch methods or inspect masks, landmarks, and the silhouette preview. Use **Refresh** after generating new results. The gallery reads local files and runs with Python's standard library. Use `--results` if you saved a run outside the default `results/` directory.

The gallery highlights the same-sleeve showcase when those examples are available. Select **Show all saved pairs** to see other runs. The showcased pairs open on **Silhouette preview** when available, and **Affine composite** is available in the same output menu. For paired long-sleeve reconstruction, this preview fills gaps in the affine warp using the worn shirt outline and recovers fold shading from the paired photo. To reproduce the 19 showcase pairs (12 transfers and 7 reconstructions), run `python3 main.py --compare --batch same_sleeve_pairs.txt`.

The short-sleeve annotations include an optional `front_neckline` array of pixel points traced along the front collar from image-left to image-right. The renderer masks out the inside-back collar and label above that curve. This correction assumes a front-view catalog photo. The silhouette preview still uses the target person's existing shirt boundary.
