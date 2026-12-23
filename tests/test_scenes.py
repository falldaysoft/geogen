"""Tests for all scenes - loads and renders each scene."""

import numpy as np
import pytest

from geogen.registry import SceneRegistry
from geogen.render import RenderOptions
from geogen.render import render_scene as geogen_render
from geogen.scenes.nature import create_nature_scene


def _build_registry() -> SceneRegistry:
    """Build the full scene registry for testing."""
    registry = SceneRegistry()
    registry.discover()
    registry.register("nature", create_nature_scene)
    return registry


_registry = _build_registry()
SCENES = list(_registry.scenes.items())

def render_scene(root, width: int = 640, height: int = 480) -> np.ndarray:
    """Render a scene with the offline renderer (instanced: a city's hundreds of trees share
    one upload) to an image array."""
    return np.asarray(geogen_render(root, RenderOptions(width=width, height=height, shadows=False)))


# One of each kind of thing the renderer draws (every scene's geometry is checked in
# test_asset_quality.py): glass, lights, text, foliage, skins, painted faces, terrain, water,
# instancing, interiors, vehicles.
RENDERED = ["car", "chair", "christmas_tree", "city", "cottage", "crossroads", "fireplace", "hotel_room_auto", "humanoid",
            "island", "jar", "jetty", "lettering", "maple_tree", "nature", "park", "people_poses", "pond", "portraits",
            "shop", "skin_test", "table_lamp", "terrain_test", "wall_mirror", "window"]


@pytest.mark.parametrize("scene_name", RENDERED)
def test_scene_renders(scene_name, built_scene):
    """The scene shows in the image: enough of it differs from the empty background."""
    color = render_scene(built_scene(scene_name))
    assert color.shape == (480, 640, 3) and color.dtype == np.uint8
    drawn = (np.abs(color.astype(int) - color[0, 0]).max(axis=2) > 8).mean()
    assert drawn > 0.02, f"Scene '{scene_name}' is {drawn:.1%} drawn"


def test_registry_discovers_all_yaml():
    """Test that the registry discovers all YAML files."""
    registry = SceneRegistry()
    registry.discover()

    # Should find all individual assets
    for asset in ["chair", "table", "bench", "fire_hydrant", "mailbox",
                  "street_lamp", "pine_tree", "maple_tree", "trashcan",
                  "house_simple", "house_peaked", "road", "sidewalk", "ground",
                  "rock_small", "rock_medium", "rock_large", "bush"]:
        assert asset in registry, f"Expected asset '{asset}' to be discovered"

    # Should find all composed scenes
    for scene in ["dining_set", "street", "street_side", "house_plot", "trees",
                  "room_with_furniture"]:
        assert scene in registry, f"Expected scene '{scene}' to be discovered"


def test_registry_register_python_scene():
    """Test that Python-coded scenes can be registered."""
    registry = SceneRegistry()
    registry.register("nature", create_nature_scene)
    assert "nature" in registry
    root = registry["nature"]()
    assert root is not None
