# Data

## VITON-HD (Zalando) dataset

1. Download the dataset from Kaggle (you need to be signed in):
   https://www.kaggle.com/datasets/marquis03/high-resolution-viton-zalando-dataset
2. Extract only the test split into `data/viton/`. From the repo root:

   ```bash
   mkdir -p data/viton
   python -c "
   import zipfile
   z = zipfile.ZipFile('PATH/TO/archive.zip')
   z.extractall('data/viton', members=[n for n in z.namelist() if n.startswith('test/') or n == 'test_pairs.txt'])
   "
   ```

   `unzip` works too if you have it installed. The train split isn't needed, because nothing in this project is trained.

Expected result:

```
data/viton/
├── test_pairs.txt
└── test/
    ├── image/                 00006_00.jpg
    ├── cloth/                 00006_00.jpg
    ├── cloth-mask/            00006_00.jpg
    ├── openpose_json/         00006_00_keypoints.json
    ├── image-parse-v3/        00006_00.png
    ├── openpose_img/
    ├── image-densepose/
    ├── agnostic-v3.2/
    └── image-parse-agnostic-v3.2/
```

Each folder has 2,032 files. `data/viton/` is gitignored.

## Custom photos

`data/custom/` is written by `mediapipe_converter/`. It has the same `image/`, `openpose_json/` and `image-parse-v3/` subfolders as `data/viton/test/`, so the pipeline reads both the same way. It is gitignored.

## Garment annotations

`data/annotations/<cloth_name>.json` holds the 13 manually estimated garment landmarks for each shirt. Include these files when submitting the project.
