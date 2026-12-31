"""Exercise geometry and cache behaviour without starting the game."""

from unittest.mock import Mock

from PIL import Image

from rl_car import caching
from rl_car.config import WINDOW_HEIGHT, WINDOW_WIDTH
from rl_car.track import align_hitbox


def test_align_hitbox():
    """Translate every vertex without mutating the input."""
    points = [(-2, 5), (3, 1)]
    assert align_hitbox(points, 1, -3) == [(-1, 2), (4, -2)]
    assert points == [(-2, 5), (3, 1)]
    assert align_hitbox([(0, 0)]) == [(WINDOW_WIDTH // 2, WINDOW_HEIGHT // 2)]
    assert align_hitbox([]) == []


def test_cache_keys_follow_image_content(tmp_path, monkeypatch):
    """Reuse identical pixels and recalculate when a file changes."""
    monkeypatch.setattr(caching, "CACHE_FILE", tmp_path / "cache.json")
    generate = Mock(side_effect=[[(2, -1)], [(0, 0)]])
    monkeypatch.setattr(caching, "hitbox_from_image", generate)
    first = tmp_path / "first.png"
    second = tmp_path / "second.png"
    image = Image.new("RGB", (2, 2), "red")
    image.save(first)
    image.save(second)

    assert caching.get_hitbox_from_cache(first) == align_hitbox([(2, -1)])
    assert [tuple(p) for p in caching.get_hitbox_from_cache(second)] == align_hitbox([(2, -1)])
    generate.assert_called_once_with(first)

    Image.new("RGB", (2, 2), "blue").save(second)
    assert caching.get_hitbox_from_cache(second) == align_hitbox([(0, 0)])
    generate.assert_called_with(second)
