# Evaluation

[Pair-level results](benchmark.csv) cover 100 distinct people, 22 garments and 800 outputs. For each sleeve group we selected 50 evenly spaced indices from the sorted arms-at-sides candidates and cycled through the annotated shirts, skipping self-pairs. All eight methods used the same pairs. Sleeve type is estimated from visible arm area. This sample favors front-facing poses.

## Silhouette agreement

We thresholded post-composite alpha at 0.5 and compared it with VITON-HD upper-clothing label 5. IoU is intersection divided by union. Uncovered area is the fraction of the original upper-clothing region outside the thresholded mask. Values are per-image means, with fallbacks included.

| Method | Short IoU | Long IoU | Mean IoU | Uncovered |
|---|---:|---:|---:|---:|
| Single least-squares affine | 74.31% | 66.88% | 70.60% | 15.21% |
| Piecewise affine with keypoints | 72.44% | 69.08% | 70.76% | 12.49% |
| Adaptive piecewise affine | 92.53% | 85.39% | 88.96% | 5.08% |
| Adaptive without neck cut | 92.84% | 85.92% | 89.38% | 4.53% |
| Adaptive without trim | 92.41% | 83.94% | 88.18% | 5.08% |
| Adaptive without occlusion | 89.69% | 83.78% | 86.73% | 5.08% |
| Adaptive without feathering | 92.64% | 85.48% | 89.06% | 4.91% |
| Adaptive with six-pixel edge fill | 93.47% | 87.51% | 90.49% | 3.30% |

The mesh alone barely changed mean IoU and lost to the single transform on short sleeves. Adding outline fitting and trimming raised mean IoU by 18.20 percentage points over the keypoint mesh. Omitting occlusion covered an average of 4,835 protected pixels per image versus zero with occlusion. Removing feathering or the neckline cut slightly improved binary overlap. That measure cannot detect hard seams or a visible inside collar.

The adaptive method and edge fill use the evaluation silhouette as an input. These numbers measure agreement with a known silhouette. They cannot establish realism, correct garment length, texture preservation or generalization to unseen poses. The benchmark uses dataset pose and parsing throughout.

## Failures

Outline fitting succeeded on 39/50 short and 29/50 long pairs. The other 32 used keypoint warping. Fourteen fallbacks involved garment contour ordering on shirts 00151_00, 00158_00 and 00259_00. When a sleeve touches the torso, the outer boundary may never reach its armpit landmark. For example, person 11412_00 with shirt 00151_00 scored 50.83% IoU and left 35.1% uncovered. Edge fill can cover narrow gaps but cannot reconstruct large missing areas.

## MediaPipe check

[Five dataset photos](pose.csv) gave a mean Euclidean error of 16.94 pixels across 30 shoulder, elbow and hip points relative to dataset OpenPose at 768×1024. Mean arm-mask IoU was 76.73%. The largest joint disagreement was 70.8 pixels at the right elbow of 00067_00. The five examples are a smoke test. Dataset estimates are imperfect references and no independent personal photos were evaluated.

## MediaPipe garment benchmark

[300 additional renders](mediapipe.csv) use the same 100 matched pairs and 22 shirts. For each pair, MediaPipe supplies both pose and parsing. Scoring uses the original dataset mask. The sleeve groups come from the dataset, independently of the predicted masks.

| Warp | 50 short pairs | 50 long pairs | Overall IoU |
|---|---:|---:|---:|
| Global affine | 72.24% | 66.31% | 69.28% |
| Piecewise affine | 70.42% | 67.57% | 69.00% |
| Adaptive | 80.30% | 74.99% | 77.65% |

Adaptive fitting succeeded on 44 short and 30 long pairs. The remaining 26 used the keypoint fallback. The gap from the dataset adaptive score includes the effect of using an estimated silhouette instead of the scoring mask. These experiments do not isolate pose accuracy from segmentation accuracy.
