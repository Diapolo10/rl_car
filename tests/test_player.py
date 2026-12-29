"""Exercise player movement without opening a game window."""

import os

import pytest

os.environ.setdefault("ARCADE_HEADLESS", "true")

from rl_car.car import Player
from rl_car.config import CAR_SPRITE, SPRITE_SCALING, WINDOW_HEIGHT, WINDOW_WIDTH
from rl_car.track import align_hitbox


@pytest.fixture
def player() -> Player:
    """Start away from the screen edges."""
    car = Player(CAR_SPRITE, SPRITE_SCALING)
    car.position = (WINDOW_WIDTH // 2, WINDOW_HEIGHT // 2)
    return car


@pytest.mark.parametrize("direction", [-1, 1])
def test_drag_stops_without_reversing(player: Player, direction: int) -> None:
    """Drag should slow the car down and stop it without changing direction."""
    player.speed = direction * 1.5 * player.drag
    player.update()
    assert player.speed == pytest.approx(direction * 0.5 * player.drag)
    player.update()
    assert player.speed == 0


@pytest.mark.parametrize("direction", [-1, 1])
def test_thrust_respects_speed_limit(player: Player, direction: int) -> None:
    """The speed limit applies in both directions."""
    player.thrust = direction * 2 * player.max_speed
    player.update()
    assert player.speed == direction * player.max_speed


@pytest.mark.parametrize(
    ("angle", "edge", "limit", "velocity"),
    [
        (0, "top", WINDOW_HEIGHT - 1, "change_y"),
        (180, "bottom", 0, "change_y"),
        (90, "left", 0, "change_x"),
        (270, "right", WINDOW_WIDTH - 1, "change_x"),
    ],
)
def test_screen_edges(player: Player, angle: int, edge: str, limit: int, velocity: str) -> None:
    """Drive into each boundary and check that outward movement stops."""
    player.angle = angle
    setattr(player, edge, limit)
    player.thrust = player.max_speed
    player.update()
    assert getattr(player, edge) == pytest.approx(limit)
    assert getattr(player, velocity) == 0


def test_align_hitbox() -> None:
    """Translate track coordinates without changing the source points."""
    points = [(-1, 2), (3, -4)]
    assert align_hitbox(points, 5, -3) == [(4, -1), (8, -7)]
    assert align_hitbox(points) == [
        (WINDOW_WIDTH // 2 - 1, WINDOW_HEIGHT // 2 + 2),
        (WINDOW_WIDTH // 2 + 3, WINDOW_HEIGHT // 2 - 4),
    ]
    assert points == [(-1, 2), (3, -4)]
