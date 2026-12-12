import numpy as np
import pytest

from analyst.perception.color import classify_vehicle_color


@pytest.mark.parametrize(
    ("bgr", "expected"),
    [
        ((10, 10, 10), "black"),
        ((245, 245, 245), "white"),
        ((128, 128, 128), "gray"),
        ((10, 10, 220), "red"),
        ((10, 130, 230), "orange"),
        ((10, 220, 230), "yellow"),
        ((20, 190, 20), "green"),
        ((220, 40, 20), "blue"),
    ],
)
def test_classify_vehicle_color_basic(bgr: tuple[int, int, int], expected: str) -> None:
    img = np.zeros((100, 100, 3), dtype=np.uint8)
    img[:, :] = bgr
    assert classify_vehicle_color(img, [10.0, 10.0, 90.0, 90.0]) == expected


def test_classify_vehicle_color_empty_crop_returns_other() -> None:
    img = np.zeros((100, 100, 3), dtype=np.uint8)
    assert classify_vehicle_color(img, [50.0, 50.0, 50.0, 50.0]) == "other"
