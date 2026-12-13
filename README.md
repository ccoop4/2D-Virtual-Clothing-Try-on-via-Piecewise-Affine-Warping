# 2D virtual clothing try-on with piecewise affine warping

Fit a photographed shirt to a front-facing person using 13 garment landmarks, body keypoints and a semantic mask. The project was inspired by *VICO-DR: A Collaborative Virtual Dressing Room for Image Consulting*.

## Run locally

Use Python 3.12 from the repository root. Follow [dataset setup](data/README.md) to put VITON-HD under `data/viton/test`. The 72 annotation files cover 37 short and 35 long garments. See the [50 added shirts](data/annotations/NEW_SHIRTS.md). Dataset images and model weights are excluded from Git.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[ui,pose,dev]'
python mediapipe_converter/download_models.py
python scripts/app.py
```

Open http://127.0.0.1:7860 and stop with Ctrl+C. Use `--port 7861` if needed. For the dataset pipeline alone, install `.[ui,dev]` and skip the model download.

1. In **Try on**, choose short sleeves, person `02460_00` and shirt `00017_00`. Toggle outline fitting or the optional six-pixel edge fill. The latter extends nearby fabric and may smear prints.
2. In **MediaPipe comparison**, independently select short or long sleeves, a person and a matching shirt. Enable **Also test every other matching shirt with MediaPipe** to see all other adaptive results in a gallery. Click **Compare methods**. Each column changes the warp. Each row changes both pose and parsing. The tab uses the same selected person and shirt, default ratios, two-pixel feathering and no edge fill. It runs on demand. Clear an upload and rerun to restore the dataset row.
3. For your own photo, upload a front-facing image showing shoulders, wrists and hips with arms apart. Select the sleeve length worn in the upload. The comparison checks visible arm area and rejects uncertain or conflicting estimates. This heuristic can misclassify crossed or hidden arms. Only the MediaPipe row is available because uploads have no reference annotations. The converter uses temporary files. Gradio may cache uploads and outputs locally.
4. In **Ablation**, disable individual stages and inspect intermediate images against the standard adaptive pipeline. The edge fill option is specific to Try on.
5. Use **Annotate** to add shirts. The sleeve filter uses an arm-area heuristic for people and manual labels for garments. Fitted results require reliable shirt boundaries. Crossed arms, tucked shirts and touching sleeves can cause artifacts.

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
python scripts/evaluate.py --count 50
python scripts/evaluate.py --mediapipe --count 50
python mediapipe_converter/compare_to_dataset.py
```

The scripts write `results/benchmark.csv`, `results/mediapipe.csv` and `results/pose.csv`. See [evaluation and limitations](evaluation/README.md) for the saved runs. If replacing a dataset under the same folder name, move its cached stats file out of `results/candidates` before running.
