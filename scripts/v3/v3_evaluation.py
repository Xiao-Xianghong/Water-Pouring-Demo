"""Independent ground-truth measurements of physical water and bottle state."""

import numpy as np
from pxr import PhysxSchema, UsdGeom
from scipy.spatial.transform import Rotation

from v3_receiver import INNER, PetBottle
from water_scene import BOTTLE_MASS, BOTTLE_PROFILE, CUP, CUP_FLOOR, WATER, cup_dimensions


class FluidEvaluation:
    def __init__(self, stage, bottle, liquid_ml, count):
        self.bottle = bottle
        self.count = count
        self.previous_points = None
        self.ml_per_particle = liquid_ml / count
        self.receiver = stage.GetPrimAtPath(CUP)
        self.pet = stage.GetPrimAtPath(CUP + "/PET").IsValid()
        self.cup = PetBottle() if self.pet else cup_dimensions(stage)
        self.cup_xy = np.asarray(
            UsdGeom.XformCache().GetLocalToWorldTransform(stage.GetPrimAtPath(CUP)).ExtractTranslation()
        )[:2]
        prim = stage.GetPrimAtPath(WATER)
        if prim.IsA(UsdGeom.PointInstancer):
            self.points = UsdGeom.PointInstancer(prim).GetPositionsAttr()
            self.sim_points = None
        else:
            self.points = UsdGeom.Points(prim).GetPointsAttr()
            self.sim_points = PhysxSchema.PhysxParticleSetAPI(prim).GetSimulationPointsAttr()
        self.dry_com = np.asarray(bottle.get_coms()[0])[0, 0]

    def sample(self):
        positions = self.sim_points.Get() if self.sim_points is not None else None
        if positions is None or len(positions) != self.count:
            positions = self.points.Get()
        if positions is None or len(positions) != self.count:
            raise RuntimeError("PhysX did not publish the water particle positions")
        points = np.asarray(positions)
        position, quaternion = (np.asarray(value)[0] for value in self.bottle.get_world_poses())
        rotation = Rotation.from_quat(quaternion[[1, 2, 3, 0]])
        local = rotation.inv().apply(points - position)
        z, radii = np.asarray(BOTTLE_PROFILE).T
        in_bottle = (
            (local[:, 2] >= z[0])
            & (local[:, 2] < z[-1])
            & (np.linalg.norm(local[:, :2], axis=1) < np.interp(local[:, 2], z, radii))
        )
        if self.pet:
            transform = np.array(UsdGeom.XformCache().GetLocalToWorldTransform(self.receiver))
            self.cup_xy = transform[3, :2]
            relative = (points - transform[3, :3]) @ transform[:3, :3].T
            z, r = INNER.T
            in_cup = (
                (relative[:, 2] >= z[0])
                & (relative[:, 2] < z[-1])
                & (np.linalg.norm(relative[:, :2], axis=1) < np.interp(relative[:, 2], z, r))
            )
        else:
            in_cup = (
                (points[:, 2] >= CUP_FLOOR)
                & (points[:, 2] < self.cup.height)
                & (np.linalg.norm(points[:, :2] - self.cup_xy, axis=1) < self.cup.radius)
            )
        # Interpolate downward crossings between physics samples for aiming diagnostics.
        crossing = {}
        if self.previous_points is not None:
            prev = self.previous_points
            down = (prev[:, 2] >= self.cup.height) & (points[:, 2] < self.cup.height) & ~in_bottle
            if down.any():
                start = prev[down]
                delta = points[down] - start
                t = (self.cup.height - start[:, 2]) / delta[:, 2]
                offset = start[:, :2] + t[:, None] * delta[:, :2] - self.cup_xy
                crossing = {
                    "rim_offset_m": np.median(offset, axis=0).tolist(),
                    "rim_crossing_ml": len(offset) * self.ml_per_particle,
                }
        self.previous_points = points.copy()
        bottle_points = local[in_bottle]
        bottle_ml = len(bottle_points) * self.ml_per_particle
        mass = bottle_ml / 1000
        wet_com = self.dry_com
        if mass:
            wet_com = (BOTTLE_MASS * self.dry_com + mass * bottle_points.mean(axis=0)) / (BOTTLE_MASS + mass)
        return {
            **crossing,
            "receiver_xy": self.cup_xy.tolist(),
            "receiver_up": transform[2, :3].tolist() if self.pet else [0, 0, 1],
            "bottle_ml": bottle_ml,
            "cup_fraction": float(in_cup.sum() * self.ml_per_particle / self.cup.capacity_ml),
            "outside_ml": (self.count - np.count_nonzero(in_bottle | in_cup)) * self.ml_per_particle,
            "bottle_system_com_m": wet_com.tolist(),
            "bottle_position_m": position.tolist(),
            "bottle_axis": rotation.apply([0, 0, 1]).tolist(),
        }
