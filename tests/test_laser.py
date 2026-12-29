"""Test laser readings without opening an Arcade window."""

import pytest
from shapely.geometry import MultiLineString, Point

from rl_car.laser import nearest_laser_hit


@pytest.mark.parametrize(
    ("start", "stop", "expected"),
    [
        ((0, 0), (10, 0), Point(2, 0)),
        ((10, 0), (0, 0), Point(8, 0)),
        ((2, 0), (10, 0), Point(2, 0)),
        ((0, 0), (5, 0), Point(2, 0)),
        ((0, 0), (1, 0), None),
    ],
)
def test_nearest_laser_hit(start, stop, expected):
    """Measure from the car, including when it starts on a border."""
    hitbox = MultiLineString([[(2, -1), (2, 1)], [(8, -1), (8, 1)]])
    assert nearest_laser_hit(start, stop, hitbox) == expected


def test_laser_overlapping_border():
    """Use the start of an overlap even when the laser also crosses another border."""
    hitbox = MultiLineString([[(4, 0), (2, 0)], [(8, -1), (8, 1)]])
    assert nearest_laser_hit((0, 0), (10, 0), hitbox) == Point(2, 0)
