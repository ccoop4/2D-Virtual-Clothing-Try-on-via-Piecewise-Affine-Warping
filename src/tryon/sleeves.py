"""Matching rules for comparison runs."""
import json
from pathlib import Path

import numpy as np

from .candidates import GROUPS, arm_fraction
from .data import UPPER_CLOTHES


def dataset_sleeve(name, fraction, annotations, paired=True):
    # VITON pairs a person with the same-ID product. Prefer its manual label.
    path = Path(annotations) / f"{name}.json"
    if paired and path.is_file():
        return json.loads(path.read_text())["sleeve"]
    return next((s for s, (lo, hi) in GROUPS.items() if lo <= fraction < hi), None)


def require_match(person, garment, annotations, paired=True, upload=False):
    if not np.any(person.parse == UPPER_CLOTHES):
        raise ValueError("No upper clothing detected. Choose a clearer photo.")
    fraction = arm_fraction(person.parse)
    if upload:
        # MediaPipe includes more of the torso than VITON. Reject ambiguous masks.
        sleeve = "long" if fraction < 0.10 else "short" if 0.18 <= fraction < 0.40 else None
    else:
        sleeve = dataset_sleeve(person.name, fraction, annotations, paired)
    if sleeve not in GROUPS:
        raise ValueError("Sleeve length is unclear. Use a front-facing photo with both arms visible.")
    if garment.sleeve != sleeve:
        raise ValueError(f"Detected {sleeve} sleeves. Select a {sleeve}-sleeve shirt.")
