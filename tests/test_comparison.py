from types import SimpleNamespace

import numpy as np

from mediapipe_converter.convert import parse_labels, pose_points
from tryon.composite import fill_edge_gaps
from tryon.warp import fit_affine


def test_body25_mapping():
    landmarks = [SimpleNamespace(x=i/100, y=0.5, visibility=0.9) for i in range(33)]
    points = pose_points(landmarks, 100, 200)
    np.testing.assert_allclose(points[[2, 5, 1, 8], 0], [12, 11, 11.5, 23.5])
    assert not points[[20, 23]].any()


def test_segmentation_singleton_channel_and_arms():
    classes = np.full((40, 40, 1), 4, np.uint8)
    classes[12, [5, 35]] = 2
    points = np.zeros((25, 3))
    points[2:5, :2] = [[5, 5], [5, 15], [5, 25]]
    points[5:8, :2] = [[35, 5], [35, 15], [35, 25]]
    points[8, 1] = 30
    labels = parse_labels(classes, points)
    assert labels[12, 5] == 15 and labels[12, 35] == 14
    assert labels[15, 20] == 5 and labels[35, 20] == 0


def test_edge_fill_respects_region_and_distance():
    cloth = np.zeros((9, 9, 3), np.uint8)
    cloth[4, 4] = [10, 20, 30]
    mask = (cloth[:, :, 0] > 0).astype(np.float32)
    region = np.ones_like(mask, bool)
    region[:, :4] = False
    extended, filled = fill_edge_gaps(cloth, mask, region, radius=2)
    assert filled[4, 6] and not filled[4, 7] and not filled[4, 3]
    np.testing.assert_array_equal(extended[4, 6], cloth[4, 4])
    assert mask.sum() == 1


def test_affine_baseline_recovers_known_transform():
    points = np.array([[1, 0], [0, 1], [0, 0], [4, 3]])
    matrix = np.array([[2, 1], [0, 3], [14, -5]])
    targets = np.c_[points, np.ones(4)] @ matrix
    np.testing.assert_allclose(fit_affine(points, targets), matrix, atol=1e-10)


def test_comparison_sleeve_matching(tmp_path):
    import pytest
    from tryon.sleeves import require_match

    for upload in (True, False):
        for sleeve, arms in (("short", 25), ("long", 5)):
            parse = np.full((10, 10), 5, dtype=np.uint8)
            parse.flat[:arms] = 14
            person = SimpleNamespace(name="test", parse=parse)
            require_match(person, SimpleNamespace(sleeve=sleeve), tmp_path, upload=upload)
            other = "short" if sleeve == "long" else "long"
            with pytest.raises(ValueError, match="Detected"):
                require_match(person, SimpleNamespace(sleeve=other), tmp_path, upload=upload)


def test_ambiguous_upload_rejected(tmp_path):
    import pytest
    from tryon.sleeves import require_match

    parse = np.full((10, 10), 5, dtype=np.uint8)
    parse.flat[:14] = 15
    with pytest.raises(ValueError, match="unclear"):
        require_match(SimpleNamespace(parse=parse), SimpleNamespace(sleeve="long"), tmp_path, upload=True)
