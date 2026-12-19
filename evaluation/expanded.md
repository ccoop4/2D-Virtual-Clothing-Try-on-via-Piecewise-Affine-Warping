# Evaluation with 72 shirts

We used 75 short and 75 long matched pairs, covering 150 people and all 72 annotated garments. Each person appears once per method. This sample uses the arms-at-sides filter and differs from the original 22-shirt run. Changes across runs cannot be attributed to the additional garments alone.

| Warp | Dataset IoU | MediaPipe IoU |
|---|---:|---:|
| Global | 67.15% | 65.91% |
| Piecewise | 68.61% | 66.71% |
| Adaptive | 91.58% | 79.06% |

See [dataset results](benchmark_72.csv) and [MediaPipe results](mediapipe_72.csv). IoU compares output alpha above 0.5 to the original upper-clothing mask. Dataset adaptive fitting uses that mask as an input. MediaPipe estimates its own mask, which makes its overlap with the dataset reference a more independent check.

Dataset adaptive fitting improved overlap over the mesh for 120 pairs and tied on 30 fallbacks. Short sleeves fit in 64/75 cases and long sleeves in 56/75. MediaPipe improved 130 pairs and tied on 20 fallbacks, fitting 72/75 short and 58/75 long. These are successful contour fits, not human judgments of realism.

On the dataset, optional six-pixel filling reduced mean uncovered area from 4.03% to 2.48%. Disabling occlusion covered 3,683 protected pixels per image on average versus zero with it enabled. MediaPipe adaptive output covered 997 dataset-protected pixels on average, indicating disagreement around body parts.

## Same-shirt appearance check

[Reconstruction results](reconstruction.csv) use 67 same-ID shirts whose people passed the pose and sleeve filters. Each image was compared to the original worn shirt on pixels inside the dataset shirt region with alpha above 0.99 for all three methods. That common area averaged 74.68% of the original shirt. Mean absolute channel errors on a 0–255 scale were 20.81 global, 20.85 piecewise and 20.87 adaptive. Adaptive improved on piecewise in 27 of 67 cases. This test found no clear appearance advantage. Lighting, shadows and folds affect the error, and the common area excludes uncovered edges. It cannot establish logo fidelity or perceived realism.

## Reproduce from the repository root

Use the same 72 annotations. The commands overwrite the corresponding CSV files.

```sh
python scripts/evaluate.py --count 75 --out evaluation/benchmark_72.csv
python scripts/evaluate.py --count 75 --mediapipe --out evaluation/mediapipe_72.csv
python evaluation/reconstruction.py
```
