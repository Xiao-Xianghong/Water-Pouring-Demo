"""Randomize the starting layout without consulting the motion planner."""

from dataclasses import dataclass

import numpy as np
from pxr import Gf, Usd, UsdGeom, Vt

from water_scene import BOTTLE, BOTTLE_OUTER, CUP, DEFAULT_CUP, WALL, WATER


@dataclass(frozen=True)
class Layout:
    bottle_xy: tuple[float, float]
    cup_xy: tuple[float, float]


def sample_layout(seed, cup_radius=DEFAULT_CUP.radius):
    rng = np.random.default_rng(seed)
    # Separate X bands keep the two containers from spawning inside each other.
    bottle = (rng.uniform(-0.155, -0.100), rng.uniform(-0.075, 0.075))
    bottle_radius = max(radius for _, radius in BOTTLE_OUTER)
    closest_x = max(-0.032, -0.100 + bottle_radius + cup_radius + WALL)
    cup = (rng.uniform(closest_x, closest_x + 0.052), int(rng.choice((-1, 1))) * rng.uniform(0.045, 0.135))
    return Layout(bottle, cup)


class ScenePlacement:
    def __init__(self, stage):
        self.stage = stage
        self.bottle = stage.GetPrimAtPath(BOTTLE).GetAttribute("xformOp:translate")
        self.cup = stage.GetPrimAtPath(CUP).GetAttribute("xformOp:translate")
        self.bottle_origin = np.asarray(self.bottle.Get())
        water = stage.GetPrimAtPath(WATER)
        self.points = None
        if water.IsA(UsdGeom.PointInstancer):
            self.points = UsdGeom.PointInstancer(water).GetPositionsAttr()
        elif water.IsA(UsdGeom.Points):
            self.points = UsdGeom.Points(water).GetPointsAttr()
        if self.points is not None:
            self.initial_points = np.asarray(self.points.Get()).copy()

    def apply(self, layout):
        # PhysX writes moving bodies to the root layer during timeline playback.
        with Usd.EditContext(self.stage, self.stage.GetRootLayer()):
            bottle_xyz = (*layout.bottle_xy, self.bottle_origin[2])
            self.bottle.Set(Gf.Vec3d(*bottle_xyz))
            self.cup.Set(Gf.Vec3d(*layout.cup_xy, 0))
            if self.points is not None:
                delta = np.asarray(bottle_xyz) - self.bottle_origin
                shifted = np.asarray(self.initial_points + delta, dtype=np.float32)
                self.points.Set(Vt.Vec3fArray.FromNumpy(shifted))
