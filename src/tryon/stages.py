import cv2
import numpy as np

from .data import FACE, GARMENT_LANDMARKS, HAIR, KP, LEFT_ARM, NECK, PANTS, RIGHT_ARM, UPPER_CLOTHES
from .debug import draw_keypoints, draw_points, draw_triangles, to_bgr
from .fit import neckline_curve, outer_contour, person_shirt_mask

LABELS = {
    HAIR: ("hair", (40, 40, 200)),
    UPPER_CLOTHES: ("upper clothes", (0, 140, 255)),
    PANTS: ("pants", (160, 60, 0)),
    NECK: ("neck", (120, 200, 255)),
    FACE: ("face", (200, 120, 255)),
    LEFT_ARM: ("left arm", (80, 220, 80)),
    RIGHT_ARM: ("right arm", (220, 220, 0)),
}
SKELETON = [
    ("neck", "r_shoulder"), ("r_shoulder", "r_elbow"), ("r_elbow", "r_wrist"),
    ("neck", "l_shoulder"), ("l_shoulder", "l_elbow"), ("l_elbow", "l_wrist"),
    ("neck", "mid_hip"), ("r_hip", "l_hip"), ("nose", "neck"),
]
N = len(GARMENT_LANDMARKS)


def color_parse(parse):
    lut = np.full((256, 3), 128, np.uint8)
    lut[0] = 0
    for label, (_, color) in LABELS.items():
        lut[label] = color
    return lut[parse]


def legend(img, labels):
    out = img.copy()
    for k, label in enumerate(labels):
        name, color = LABELS.get(label, (f"label {label}", (128, 128, 128)))
        y = 50 + 26 * k
        cv2.rectangle(out, (10, y - 16), (30, y + 4), color, -1)
        cv2.rectangle(out, (10, y - 16), (30, y + 4), (255, 255, 255), 1)
        cv2.putText(out, name, (38, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 3)
        cv2.putText(out, name, (38, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1)
    return out


def tint(img, mask, color, strength=0.55):
    out = img.copy()
    m = mask.astype(bool)
    out[m] = (out[m] * (1 - strength) + np.array(color) * strength).astype(np.uint8)
    return out


def draw_outline(img, mask, color=(0, 220, 0), thickness=2):
    out = img.copy()
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(out, contours, -1, color, thickness)
    return out


def shirt_region(person, r):
    return r.person_mask if r.person_mask is not None else person_shirt_mask(person.parse, person.keypoints)


def stage_parse(person, garment, r, s):
    img = cv2.addWeighted(person.image, 0.35, color_parse(person.parse), 0.65, 0)
    return legend(img, [l for l in np.unique(person.parse) if l != 0]), "Dataset parse map (image-parse-v3)."


def stage_keypoints(person, garment, r, s):
    img = person.image.copy()
    kp = person.keypoints
    for a, b in SKELETON:
        if kp[KP[a], 2] > 0 and kp[KP[b], 2] > 0:
            cv2.line(img, tuple(np.round(kp[KP[a], :2]).astype(int)), tuple(np.round(kp[KP[b], :2]).astype(int)), (255, 160, 0), 3)
    return draw_keypoints(img, kp), "Dataset OpenPose keypoints (openpose_json), upper body."


def stage_person_region(person, garment, r, s):
    m = shirt_region(person, r)
    img = draw_outline(tint(person.image, m, (0, 220, 0), 0.35), m)
    note = "The person's current shirt (label 5 plus hair over it), used as the template for the outline fit."
    if not r.fitted:
        note += " Shown for reference only: the outline fit is off or failed, so this run doesn't use it."
    return img, note


def stage_cloth_mask(person, garment, r, s):
    return to_bgr(garment.mask), "Dataset cloth mask, thresholded at 128."


def stage_neck_cut(person, garment, r, s):
    removed = (garment.mask > 0.5) & (r.garment_mask < 0.5)
    img = tint(garment.image, removed, (255, 0, 255), 0.8)
    L = dict(zip(GARMENT_LANDMARKS, garment.landmarks))
    curve = neckline_curve(L["neck_r"], L["neck_front"], L["neck_l"])
    cv2.polylines(img, [np.round(curve).astype(np.int32)], False, (0, 220, 0), 2, cv2.LINE_AA)
    if not s["neck_cut"]:
        return img, "Neck opening cut is OFF: the inside of the shirt (magenta area when on) stays in the mask."
    return img, f"Magenta = inside of the shirt removed before warping ({int(removed.sum())} px). Green = front neckline curve."


def stage_landmarks(person, garment, r, s):
    img = draw_points(garment.image, r.src_pts[N:], None, (255, 120, 0), radius=3) if r.fitted else garment.image
    img = draw_points(img, garment.landmarks, GARMENT_LANDMARKS, (0, 0, 255), radius=6, font_scale=0.55)
    note = "Red = your 13 annotated landmarks."
    if r.fitted:
        note += f" Blue = {len(r.src_pts) - N} extra edge points used by the outline fit."
    return img, note


def stage_initial_targets(person, garment, r, s):
    img = draw_keypoints(person.image, person.keypoints)
    img = draw_points(img, r.initial_targets, GARMENT_LANDMARKS, (0, 0, 255), radius=6, font_scale=0.55)
    return img, "First-guess targets from keypoints and RATIOS (blue = keypoints, red = targets)."


def stage_fitted_targets(person, garment, r, s):
    img = draw_outline(person.image, shirt_region(person, r))
    if r.fitted:
        img = draw_points(img, r.dst_pts[N:], None, (255, 120, 0), radius=3)
        img = draw_points(img, r.targets, GARMENT_LANDMARKS, (0, 0, 255), radius=6, font_scale=0.55)
        return img, "Landmarks snapped onto the person's shirt outline (red), plus matched edge points (blue)."
    img = draw_points(img, r.targets, GARMENT_LANDMARKS, (0, 0, 255), radius=6, font_scale=0.55)
    return img, f"Not fitted ({r.note}). Showing the keypoint targets that were used instead."


def stage_garment_mesh(person, garment, r, s):
    img = draw_triangles(garment.image, r.src_pts, r.triangles)
    return draw_points(img, r.src_pts, None, (0, 0, 255), radius=3), f"{len(r.triangles)} triangles on the shirt."


def stage_person_mesh(person, garment, r, s):
    img = draw_triangles(person.image, r.dst_pts, r.triangles)
    bad = r.triangles[r.flipped]
    if len(bad):
        img = draw_triangles(img, r.dst_pts, bad, (0, 0, 255))
    note = f"The same triangles after warping. {len(bad)} folded (red)"
    note += ", drawn first so their neighbours cover them." if len(bad) else "."
    return img, note


def stage_warped_cloth(person, garment, r, s):
    return np.where(r.raw_warped_mask[..., None] > 0.5, r.warped_cloth, 128).astype(np.uint8), "Warped shirt on grey."


def stage_raw_mask(person, garment, r, s):
    return to_bgr(r.raw_warped_mask), "Warped shirt mask before trimming."


def stage_trimmed_mask(person, garment, r, s):
    img = to_bgr(r.warped_mask)
    if r.trim_region is None:
        why = "trim is OFF" if not s["trim"] else "the outline fit was not used"
        return img, f"Not trimmed: {why}. Same as the mask before trimming."
    return draw_outline(img, r.trim_region), "Warped mask after trimming to the person's shirt region (green line)."


def stage_occlusion(person, garment, r, s):
    if not r.occluder_mask.any():
        return person.image, "Occlusion is OFF: nothing is kept in front of the shirt."
    img = person.image.copy()
    colored = color_parse(person.parse)
    img[r.occluder_mask] = (img[r.occluder_mask] * 0.35 + colored[r.occluder_mask] * 0.65).astype(np.uint8)
    present = [l for l in np.unique(person.parse[r.occluder_mask])]
    return legend(img, present), "Pixels kept in front of the shirt."


def stage_alpha(person, garment, r, s):
    return to_bgr(r.alpha), "Final alpha: how much of the shirt is blended in at each pixel."


def stage_output(person, garment, r, s):
    return r.output, "Output with the selected components."


STAGES = {
    "1. Person: parse map": stage_parse,
    "2. Person: pose keypoints": stage_keypoints,
    "3. Person: shirt region (fit template)": stage_person_region,
    "4. Shirt: cloth mask": stage_cloth_mask,
    "5. Shirt: neck opening cut": stage_neck_cut,
    "6. Shirt: landmarks and edge points": stage_landmarks,
    "7. Person: keypoint targets (first guess)": stage_initial_targets,
    "8. Person: fitted targets on shirt outline": stage_fitted_targets,
    "9. Shirt: triangle mesh": stage_garment_mesh,
    "10. Person: warped triangle mesh": stage_person_mesh,
    "11. Warped shirt": stage_warped_cloth,
    "12. Warped mask (before trim)": stage_raw_mask,
    "13. Warped mask (after trim)": stage_trimmed_mask,
    "14. Occlusion mask": stage_occlusion,
    "15. Final alpha": stage_alpha,
    "16. Output": stage_output,
}


def render_stage(name, person, garment, result, settings):
    return STAGES[name](person, garment, result, settings)
