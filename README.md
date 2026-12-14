# 2D virtual clothing try-on with piecewise affine warping

**CS 445 project by Charles Cooper, Arthur Liu and Akshay Akhileshwaran**

Fit a photographed shirt to a front-facing person using 13 garment landmarks, body keypoints and a semantic mask. The project was inspired by *VICO-DR: A Collaborative Virtual Dressing Room for Image Consulting*.

## Run locally

Use Python 3.12 from the repository root. Follow [dataset setup](data/README.md) to put VITON-HD under `data/viton/test`. The 72 annotation files cover 37 short and 35 long garments. See the [50 added shirts](data/annotations/NEW_SHIRTS.md). Dataset images and model weights are excluded from Git.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python mediapipe_converter/download_models.py
python scripts/app.py
```

Open http://127.0.0.1:7860 and stop with Ctrl+C. Use `--port 7861` if needed. For the dataset pipeline alone, install `.[ui,dev]` and skip the model download.

1. In **Try on**, choose short sleeves, person `02460_00` and shirt `00017_00`. Toggle outline fitting or the optional six-pixel edge fill. The latter extends nearby fabric and may smear prints.
2. In **MediaPipe comparison**, independently select short or long sleeves, a person and a matching shirt. Enable **Also test every other matching shirt with MediaPipe** to see all other adaptive results in a gallery. Click **Compare methods**. Each column changes the warp. Each row changes both pose and parsing. The tab uses the same selected person and shirt, default ratios, two-pixel feathering and no edge fill. It runs on demand. Clear an upload and rerun to restore the dataset row.
3. For your own photo, upload a front-facing image showing shoulders, wrists and hips with arms apart. Select the sleeve length worn in the upload. The comparison checks visible arm area and rejects uncertain or conflicting estimates. This heuristic can misclassify crossed or hidden arms. Only the MediaPipe row is available because uploads have no reference annotations. The converter uses temporary files. Gradio may cache uploads and outputs locally.
4. In **Independent photos**, upload one or more front-facing photos with the same sleeve length. Select a matching shirt and click **Test photos** to compare the original with three warps. Download the CSV log for fit details and skipped photos.
5. In **Ablation**, disable individual stages and inspect intermediate images against the standard adaptive pipeline. The edge fill option is specific to Try on.
6. Use **Annotate** to add shirts. The sleeve filter uses an arm-area heuristic for people and manual labels for garments. Fitted results require reliable shirt boundaries. Crossed arms, tucked shirts and touching sleeves can cause artifacts.

## Approach

We map 13 points on a flat product photo to a person wearing the same sleeve length. Shoulder width sets the horizontal scale and the neck-to-hip direction sets the torso axis. The three methods differ in how much of the garment can move independently.

| Method | Correspondence and warp |
|---|---|
| Global affine | Solve one least-squares affine map for all 13 pairs. Moving a cuff also affects the collar. |
| Piecewise affine | Use the global map for four image corners, triangulate the 17 source points and solve an affine map per triangle. |
| Adaptive piecewise affine | Match landmarks along two shirt contours, add six points per intervening arc and triangulate up to 91 pairs. Fall back to the sparse mesh when the boundary checks fail. |

## Implementation details and code organization

1. **Inputs.** [data.py](src/tryon/data.py) loads the person image, BODY_25 keypoints, segmentation labels, garment mask and annotation JSON. For uploads, [convert.py](mediapipe_converter/convert.py) translates MediaPipe predictions into the same files. The warp can then use either pose source.
2. **Targets.** [landmarks.py](src/tryon/landmarks.py) computes body targets. Short sleeves follow the upper arm and scale with the product's proportions. Long cuffs sit across the wrist perpendicular to the forearm.
3. **Outline fit.** [fit.py](src/tryon/fit.py) cuts the collar, finds the largest connected shirt region and matches boundary points. It checks cyclic order and limits snapping to 60% of shoulder width. The extra points divide each corresponding arc into seven equal lengths.
4. **Rendering.** [pipeline.py](src/tryon/pipeline.py) selects the fitted mesh or fallback. [warp.py](src/tryon/warp.py) uses SciPy Delaunay triangulation and OpenCV to sample each destination triangle inside its bounding box. The same mesh warps color and opacity. [baseline.py](src/tryon/baseline.py) provides the single-transform comparison.
5. **Compositing.** [composite.py](src/tryon/composite.py) feathers the mask and restores foreground body parts by zeroing their opacity. Optional cleanup fills gaps within six pixels of covered fabric. The blend is `alpha * warped_shirt + (1 - alpha) * person`.
6. **Inspection.** [app.py](scripts/app.py) provides the Gradio interface. [evaluate.py](scripts/evaluate.py) measures mask overlap. [reconstruction.py](evaluation/reconstruction.py) measures color error inside shared, fully covered regions. [tests](tests/) covers geometry, masks and matching.

After setup, reproduce the two mesh outputs from Figure 1 in separate directories.

```sh
python scripts/run_tryon.py --person 00013_00 --cloth 00017_00 --debug --out results/adaptive
python scripts/run_tryon.py --person 00013_00 --cloth 00017_00 --debug --no-fit --out results/piecewise
```

## Standalone conversion

The [converter](mediapipe_converter/convert.py) can run in an independent environment with MediaPipe 1.4.0, Pillow, NumPy and opencv-contrib-python. It pads images to 768×1024, maps Heavy pose landmarks to BODY_25 and estimates shirt, hair, face, neck and arms from multiclass selfie masks. Clothing below the hip midpoint is excluded. Arm labels use distance to shoulder–elbow–wrist lines. The core reads files without importing MediaPipe.

```sh
python mediapipe_converter/convert.py --input photos --out data/custom --palette data/viton/test/image-parse-v3/00006_00.png
python scripts/run_tryon.py --root data/custom --person my_photo --cloth 00017_00 --debug
```

Use a file or directory with unique filename stems. Replace `my_photo` with the stem. Matching output filenames are overwritten. Omitting the palette preserves label indices with grayscale display colors.

## Reproduce the experiments

```sh
python -m pytest -q
python scripts/evaluate.py --count 75
python scripts/evaluate.py --mediapipe --count 75
python mediapipe_converter/compare_to_dataset.py
```

The scripts write `results/benchmark.csv`, `results/mediapipe.csv` and `results/pose.csv`. See [the 72-shirt paper results](evaluation/expanded.md) for the saved runs and reconstruction command. The [earlier study](evaluation/README.md) used 22 shirts. If replacing a dataset under the same folder name, move its cached stats file out of `results/candidates` before running.

## Acknowledgment

We used OpenAI’s ChatGPT and Anthropic's Claude models to assist with algorithm development, code implementation, debugging, garment annotation, MediaPipe integration, experimental evaluation, documentation and report preparation, in line with course policies.

"You may use ChatGPT and code assistants to complete your projects, acknowledging them as you would StackOverflow and other sources. You may not use AI assistants or services in exams."
