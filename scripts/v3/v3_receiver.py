"""Open, freestanding PET receiver. All lengths in metres."""
from dataclasses import dataclass
import math
import numpy as np
from pxr import Gf, PhysxSchema, UsdGeom, UsdPhysics, UsdShade
from water_scene import CUP, bind, collider, material, mesh, resize_cup, rigid

# Smooth inner bore for SDF contacts. The outer ribs are cosmetic.
INNER = (
    np.array(
        [(3, 21), (7, 24.5), (12, 25), (93, 25), (100, 24), (107, 21), (115, 14), (119, 11.3), (137, 11.3)]
    )
    * 0.001
)


@dataclass(frozen=True)
class PetBottle:
    height: float = INNER[-1, 0]
    radius: float = INNER[:, 1].max()
    mass: float = 0.0085

    @property
    def capacity_ml(self):
        z, r = INNER.T
        return float(np.pi / 3 * np.sum(np.diff(z) * (r[:-1] ** 2 + r[:-1] * r[1:] + r[1:] ** 2)) * 1e6)


def revolved(stage, path, profile, sides=64):
    points, faces = [], []
    for i, (z, radius) in enumerate(profile):
        for j in range(sides):
            angle = 2 * math.pi * j / sides
            points.append(Gf.Vec3f(radius * math.cos(angle), radius * math.sin(angle), z))
            if i:
                a, b = (i - 1) * sides + j, (i - 1) * sides + (j + 1) % sides
                faces.append((a, b, b + sides, a + sides))
    faces.extend([tuple(reversed(range(sides))), tuple(range(len(points) - sides, len(points)))])
    return mesh(stage, path, points, faces)


def make_pet(stage, prim):
    rigid(prim, PetBottle.mass)
    outer = (
        np.array(
            [
                (0, 22),
                (5, 26),
                (12, 27),
                (93, 27),
                (101, 26),
                (109, 22.5),
                (117, 15.5),
                (120, 13.5),
                (137, 13.5),
            ]
        )
        * 0.001
    )
    shell = revolved(stage, CUP + "/Collision", np.vstack((outer, INNER[::-1])), 40)
    UsdGeom.Imageable(shell).CreateVisibilityAttr("invisible")
    collider(shell, UsdShade.Material.Get(stage, "/World/Looks/Contact"))
    UsdPhysics.MeshCollisionAPI.Apply(shell).CreateApproximationAttr("sdf")
    PhysxSchema.PhysxSDFMeshCollisionAPI.Apply(shell).CreateSdfResolutionAttr(192)
    clear = material(stage, "ClearPET", (0.63, 0.83, 0.89), opacity=0.09)
    ribs = [(0, 22), (1, 24), (4, 26), (8, 27), (11, 27)]
    for z in (14, 21, 28, 77, 84, 91):
        ribs.extend([(z - 2, 27), (z - 1, 26.3), (z, 26.1), (z + 1, 26.3), (z + 2, 27)])
    ribs.extend(
        [
            (97, 26.8),
            (101, 26),
            (105, 24.5),
            (109, 22.5),
            (113, 19),
            (117, 15.5),
            (119, 13.5),
            (120, 13.5),
            (120.5, 16),
            (122, 16),
            (122.5, 13.5),
        ]
    )
    for z in (126, 130, 134):
        ribs.extend([(z - 1, 13.5), (z, 14.5), (z + 1, 13.5)])
    ribs.extend([(136.5, 13.5), (137, 13), (137, 11.3)])
    body = revolved(stage, CUP + "/PET", np.vstack((np.array(ribs) * 0.001, INNER[-2::-1])))
    bind(body, clear)


def set_receiver(stage, dimensions):
    # Rebuild only the receiver while stopped. The cup fields stay in the window.
    xyz = stage.GetPrimAtPath(CUP).GetAttribute("xformOp:translate").Get()
    stage.RemovePrim(CUP)
    obj = UsdGeom.Xform.Define(stage, CUP)
    obj.AddTranslateOp().Set(xyz)
    if isinstance(dimensions, PetBottle):
        obj.AddOrientOp().Set(Gf.Quatf(1))
        make_pet(stage, obj.GetPrim())
    else:
        resize_cup(stage, dimensions)
