"""Oracle BEV actor loop with fake actors (D-037): drive-over debris is neither an object nor a vehicles-channel cell;
a cone at the same spot is both. Runs the real OracleBEV.get() with CarlaDataProvider patched (no server)."""

import sys
from pathlib import Path

import numpy as np
import pytest

B2D = Path.home() / "av/Bench2Drive"
sys.path[:0] = [str(B2D / "scenario_runner"), str(B2D / "leaderboard")]
carla = pytest.importorskip("carla")
oracle = pytest.importorskip("bev.oracle")

from bev.channels import CHANNELS
from bev.parked import is_drive_over
from core.types import EgoState


class FakeActor:
    def __init__(self, aid, type_id, x, y, ext=(0.5, 0.5)):
        self.id, self.type_id, self.attributes = aid, type_id, {}
        self._tr = carla.Transform(carla.Location(x=x, y=y, z=0.0), carla.Rotation())
        self.bounding_box = carla.BoundingBox(carla.Location(), carla.Vector3D(ext[0], ext[1], 0.1))

    def get_transform(self):
        return self._tr

    def get_location(self):
        return self._tr.location

    def get_velocity(self):
        return carla.Vector3D()


class FakeActorList(list):
    def filter(self, pattern):
        prefix = pattern.rstrip("*")
        return [a for a in self if a.type_id.startswith(prefix)]


class FakeWorld:
    def __init__(self, actors):
        self._actors = FakeActorList(actors)

    def get_actors(self):
        return self._actors


class FakeMapLayer:
    def render(self, ex, ey, eyaw):
        z = np.zeros((oracle.GridSpec().height, oracle.GridSpec().width), np.float32)
        return z, z.copy(), z.copy()


def run_oracle(monkeypatch, prop_type):
    hero = FakeActor(0, "vehicle.lincoln.mkz_2020", 0.0, 0.0)
    prop = FakeActor(7, prop_type, 10.0, 0.0, ext=(1.0, 1.0))
    world = FakeWorld([hero, prop])
    monkeypatch.setattr(oracle.CarlaDataProvider, "get_world", staticmethod(lambda: world))
    monkeypatch.setattr(oracle.CarlaDataProvider, "get_hero_actor", staticmethod(lambda: hero))
    o = oracle.OracleBEV()
    o._map_layer = FakeMapLayer()  # skip _lazy_init's map build; lights/signs stay empty
    return o.get(None, EgoState(x=0.0, y=0.0, yaw=0.0, speed=0.0, t=0.0))


@pytest.mark.parametrize("tid", ["static.prop.dirtdebris01", "static.prop.dirtdebris02"])
def test_drive_over_debris_is_not_an_obstacle(monkeypatch, tid):
    bev = run_oracle(monkeypatch, tid)
    assert bev.objects == []
    assert bev.grid[CHANNELS.index("vehicles")].sum() == 0


def test_a_cone_at_the_same_spot_still_is(monkeypatch):
    bev = run_oracle(monkeypatch, "static.prop.constructioncone")
    assert [o.kind for o in bev.objects] == ["static"]
    assert bev.grid[CHANNELS.index("vehicles")].sum() > 0


def test_drive_over_list_is_only_debris():
    assert is_drive_over("static.prop.dirtdebris03")
    for solid in ("static.prop.constructioncone", "static.prop.streetbarrier", "static.prop.mesh",
                  "static.prop.trafficwarning", "static.prop.warningaccident", "static.prop.brokentile01"):
        assert not is_drive_over(solid)
