"""Convert MediaPipe and OpenPose detections to anatomical pixel landmarks."""
import json

import cv2
import numpy as np

NAMES = tuple(
    f"{side}_{joint}"
    for side in ("left", "right")
    for joint in ("shoulder", "elbow", "wrist", "hip")
)


def openpose(path):
    people = json.loads(path.read_text())["people"]
    if not people:
        raise ValueError(f"No OpenPose detection in {path}")
    candidates = [np.array(p["pose_keypoints_2d"]).reshape(-1, 3) for p in people]
    detection = max(candidates, key=lambda points: points[:, 2].sum())
    selected = detection[[5, 6, 7, 12, 2, 3, 4, 9]]
    return dict(zip(NAMES, selected[:, :2].astype(np.float32))), dict(zip(NAMES, selected[:, 2]))


def mediapipe_pose(person, model):
    import mediapipe as mp

    options = mp.tasks.vision.PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(model)),
        output_segmentation_masks=True,
    )
    rgb = cv2.cvtColor(person, cv2.COLOR_BGR2RGB)
    with mp.tasks.vision.PoseLandmarker.create_from_options(options) as detector:
        result = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
    if not result.pose_landmarks:
        raise ValueError("MediaPipe detected no person")
    height, width = person.shape[:2]
    points = [result.pose_landmarks[0][i] for i in (11, 13, 15, 23, 12, 14, 16, 24)]
    coordinates = np.array([(p.x * width, p.y * height) for p in points], np.float32)
    segmentation = result.segmentation_masks[0].numpy_view().copy()
    return dict(zip(NAMES, coordinates)), dict(zip(NAMES, [p.visibility for p in points])), segmentation
