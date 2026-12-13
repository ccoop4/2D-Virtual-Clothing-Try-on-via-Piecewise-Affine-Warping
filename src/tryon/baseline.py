"""Single least-squares affine transform for comparison with the mesh."""
import cv2

from .composite import composite
from .fit import cut_neck_opening
from .landmarks import body_targets
from .warp import fit_affine


def global_affine(person, garment):
    targets = body_targets(person.keypoints, garment.landmarks, garment.sleeve)
    matrix = fit_affine(garment.landmarks, targets).T
    size = person.image.shape[1::-1]
    mask = cut_neck_opening(garment.mask, garment.landmarks)
    return composite(person.image, cv2.warpAffine(garment.image, matrix, size),
                     cv2.warpAffine(mask, matrix, size), person.parse, 2.0)
