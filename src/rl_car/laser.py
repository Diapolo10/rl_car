"""Laser intersections with the track."""

from __future__ import annotations

from typing import TYPE_CHECKING

from shapely.geometry import LineString, Point
from shapely.ops import nearest_points

if TYPE_CHECKING:
    from shapely.geometry import MultiLineString


def nearest_laser_hit(
    start: tuple[float, float],
    stop: tuple[float, float],
    hitbox: MultiLineString,
) -> Point | None:
    """Return the first point where the laser touches a track border."""
    hits = LineString((start, stop)).intersection(hitbox)
    if hits.is_empty:
        return None
    if isinstance(hits, Point):
        return hits

    # Shapely does not order intersections by distance along the laser.
    return nearest_points(Point(start), hits)[1]
