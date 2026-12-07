"""Author the bottle, cup, and the driven fixture used for fluid validation."""

from dataclasses import dataclass
import math
import os
from pathlib import Path

import numpy as np
from omni.physx.scripts import particleUtils
from pxr import Gf, PhysxSchema, Sdf, UsdGeom, UsdLux, UsdPhysics, UsdShade, Vt

PHYSICS = "/World/Physics"
FIXED = "/World/Fixture/Fixed"
BOTTLE = "/World/Bottle"
CUP = "/World/Cup"
TASK_CAMERA = "/World/TaskCamera"
WATER = "/World/Water"
HZ = 480
BOTTLE_X = -0.115
BOTTLE_Z = 0.105
BOTTLE_PIVOT = 0.063
BOTTLE_MASS = 0.040
BOTTLE_OUTER = ((0.000, 0.0236), (0.006, 0.028), (0.020, 0.0289), (0.033, 0.028),
                (0.047, 0.0256), (0.074, 0.02375), (0.088, 0.0243), (0.115, 0.028),
                (0.143, 0.028), (0.156, 0.027), (0.169, 0.0243), (0.181, 0.020),
                (0.192, 0.014), (0.1974, 0.0168))
CUP_X = -0.020
CUP_Y = 0.085
CUP_RADIUS = 0.033
CUP_FLOOR = 0.003
CUP_RIM = 0.057
WATER_ML = 235.0
SPACING = 0.003
WALL = 0.003
BOTTLE_WALL = 0.0028
BOTTLE_FLOOR_THICKNESS = 0.005
BOTTLE_BASE_BELOW_ORIGIN = 0.0
BOTTLE_PROFILE = ((BOTTLE_FLOOR_THICKNESS, 0.0244),
                  *((z, r - BOTTLE_WALL) for z, r in BOTTLE_OUTER[1:-1]),
                  (BOTTLE_OUTER[-1][0], 0.0135))
SIDES = 32


@dataclass(frozen=True)
class CupDimensions:
    height: float = CUP_RIM
    radius: float = CUP_RADIUS

    def __post_init__(self):
        if not math.isfinite(self.height) or self.height <= CUP_FLOOR:
            raise ValueError(f"Cup height must exceed the {CUP_FLOOR * 1000:g} mm base thickness")
        if not math.isfinite(self.radius) or self.radius <= 0:
            raise ValueError("Cup inner radius must be positive")

    @property
    def capacity_ml(self):
        return math.pi * self.radius**2 * (self.height - CUP_FLOOR) * 1e6


DEFAULT_CUP = CupDimensions()
CUP_ML = DEFAULT_CUP.capacity_ml


def cup_dimensions(stage):
    bottom = UsdGeom.Cylinder.Get(stage, CUP + "/Bottom")
    shell = UsdGeom.Mesh.Get(stage, CUP + "/Wall/Shell")
    height = max(point[2] for point in shell.GetPointsAttr().Get())
    return CupDimensions(round(height, 9), bottom.GetRadiusAttr().Get() - WALL)


def initial_water_ml(stage):
    water = stage.GetPrimAtPath(WATER)
    return float(UsdPhysics.MassAPI(water).GetMassAttr().Get() or 0) * 1000 if water else 0.0


def material(stage, name, color, opacity=1.0):
    path = "/World/Looks/" + name
    look = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, path + "/Shader")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.32)
    shader.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(opacity)
    look.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    return look


def bind(prim, look, purpose=""):
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(look, materialPurpose=purpose)


def collider(prim, surface):
    UsdPhysics.CollisionAPI.Apply(prim)
    PhysxSchema.PhysxCollisionAPI.Apply(prim).CreateContactOffsetAttr(0.00065)
    bind(prim, surface, "physics")


def box(stage, path, center, size, look, surface):
    cube = UsdGeom.Cube.Define(stage, path)
    cube.CreateSizeAttr(1)
    cube.AddTranslateOp().Set(Gf.Vec3d(*center))
    cube.AddScaleOp().Set(Gf.Vec3f(*size))
    bind(cube.GetPrim(), look)
    collider(cube.GetPrim(), surface)


def resize_cup(stage, dimensions):
    ceramic = UsdShade.Material.Get(stage, "/World/Looks/Cup")
    surface = UsdShade.Material.Get(stage, "/World/Looks/Contact")
    bottom = UsdGeom.Cylinder.Get(stage, CUP + "/Bottom")
    if not bottom:
        bottom = UsdGeom.Cylinder.Define(stage, CUP + "/Bottom")
        bottom.CreateHeightAttr(CUP_FLOOR)
        bottom.AddTranslateOp().Set(Gf.Vec3d(0, 0, CUP_FLOOR / 2))
        bind(bottom.GetPrim(), ceramic)
        collider(bottom.GetPrim(), surface)
    outer_radius = dimensions.radius + WALL
    bottom.CreateRadiusAttr(outer_radius)
    wall(stage, CUP + "/Wall", CUP_FLOOR, dimensions.height, (dimensions.radius,) * 2,
         (outer_radius,) * 2, ceramic, surface)


def wall(stage, path, lower, upper, inner, outer, look, surface=None):
    """One closed shell mesh for rendering, or convex wedge shapes for collision."""
    faces = ((0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7))
    points, quads = [], []
    for side in range(SIDES):
        for z, inner_r, outer_r in ((lower, inner[0], outer[0]), (upper, inner[1], outer[1])):
            a, b = (2 * math.pi * i / SIDES for i in (side, side + 1))
            for radius, angle in ((inner_r, a), (outer_r, a), (outer_r, b), (inner_r, b)):
                points.append(Gf.Vec3f(radius * math.cos(angle), radius * math.sin(angle), z))
        offset = 8 * side
        if surface is not None:
            part = mesh(stage, f"{path}/Wedge{side:02}", points[offset:offset + 8], faces)
            UsdGeom.Imageable(part).CreateVisibilityAttr(UsdGeom.Tokens.invisible)
            UsdPhysics.MeshCollisionAPI.Apply(part).CreateApproximationAttr("convexHull")
            collider(part, surface)
        # Exclude the radial seam faces from the rendered surface.
        quads.extend(tuple(offset + i for i in face) for index, face in enumerate(faces) if index not in (2, 4))
    if look is not None:
        bind(mesh(stage, path + "/Shell", points, quads), look)


def mesh(stage, path, points, faces):
    obj = UsdGeom.Mesh.Define(stage, path)
    obj.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    obj.CreatePointsAttr(points)
    obj.CreateFaceVertexCountsAttr([len(face) for face in faces])
    obj.CreateFaceVertexIndicesAttr([index for face in faces for index in face])
    return obj.GetPrim()


def pose(stage, path, xyz):
    obj = UsdGeom.Xform.Define(stage, path)
    obj.AddTranslateOp().Set(Gf.Vec3d(*xyz))
    return obj.GetPrim()


def rigid(prim, mass):
    UsdPhysics.RigidBodyAPI.Apply(prim)
    UsdPhysics.MassAPI.Apply(prim).CreateMassAttr(mass)


def bottle_sdf(stage, surface):
    """Use a continuous, open-neck shell with a closed floor for physical contacts."""
    profile = [*BOTTLE_OUTER, *reversed(BOTTLE_PROFILE)]
    points = []
    for z, radius in profile:
        for side in range(SIDES):
            angle = 2 * math.pi * side / SIDES
            points.append(Gf.Vec3f(radius * math.cos(angle), radius * math.sin(angle), z))
    faces = []
    for ring in range(len(profile) - 1):
        for side in range(SIDES):
            following = (side + 1) % SIDES
            low, high = ring * SIDES, (ring + 1) * SIDES
            faces.append((low + side, low + following, high + following, high + side))
    faces.append(tuple(reversed(range(SIDES))))
    faces.append(tuple(range((len(profile) - 1) * SIDES, len(profile) * SIDES)))
    shell = mesh(stage, BOTTLE + "/Shell", points, faces)
    UsdGeom.Imageable(shell).CreateVisibilityAttr(UsdGeom.Tokens.invisible)
    collider(shell, surface)
    UsdPhysics.MeshCollisionAPI.Apply(shell).CreateApproximationAttr("sdf")
    PhysxSchema.PhysxSDFMeshCollisionAPI.Apply(shell).CreateSdfResolutionAttr(224)


def bottle_visual(stage, look):
    asset = Path(__file__).resolve().parents[2] / "assets" / "RoboTwinBottle.usda"
    layer_path = stage.GetRootLayer().realPath
    reference = os.path.relpath(asset, Path(layer_path).parent) if layer_path else str(asset)
    visual = UsdGeom.Xform.Define(stage, BOTTLE + "/Visual").GetPrim()
    visual.GetReferences().AddReference(reference)
    bind(visual, look)
    label = material(stage, "BottleLabel", (0.035, 0.24, 0.19))
    bind(stage.GetPrimAtPath(BOTTLE + "/Visual/Label"), label)


def fixture(stage, bottle):
    pivot = (BOTTLE_X, 0, BOTTLE_Z + BOTTLE_PIVOT)
    base = pose(stage, "/World/Fixture/Base", pivot)
    rigid(base, 1.0)
    fixed = UsdPhysics.FixedJoint.Define(stage, FIXED)
    fixed.CreateBody1Rel().SetTargets([base.GetPath()])
    fixed.CreateLocalPos0Attr(Gf.Vec3f(*pivot))
    UsdPhysics.ArticulationRootAPI.Apply(fixed.GetPrim())
    joint = UsdPhysics.RevoluteJoint.Define(stage, "/World/Fixture/Tilt")
    joint.CreateBody0Rel().SetTargets([base.GetPath()])
    joint.CreateBody1Rel().SetTargets([bottle.GetPath()])
    joint.CreateLocalPos1Attr(Gf.Vec3f(0, 0, BOTTLE_PIVOT))
    joint.CreateAxisAttr("Y")
    joint.CreateLowerLimitAttr(-10.0)
    joint.CreateUpperLimitAttr(130.0)
    drive = UsdPhysics.DriveAPI.Apply(joint.GetPrim(), "angular")
    drive.CreateTypeAttr("force")
    drive.CreateStiffnessAttr(12.0)
    drive.CreateDampingAttr(0.25)
    drive.CreateMaxForceAttr(5.0)
    drive.CreateTargetPositionAttr(0.0)


def water_particles(stage, location, volume_ml, bottle_z, cup_xy, dimensions):
    fluid_rest = 0.00166
    system = particleUtils.add_physx_particle_system(
        stage, "/World/Fluid", simulation_owner=Sdf.Path(PHYSICS),
        contact_offset=0.0027, rest_offset=0.0018, particle_contact_offset=0.0026,
        solid_rest_offset=0.0021, fluid_rest_offset=fluid_rest, enable_ccd=True,
        solver_position_iterations=12, max_neighborhood=96,
    )
    look = material(stage, "Water", (0.015, 0.16, 0.78))
    particleUtils.AddPBDMaterialWater(look.GetPrim())
    bind(system.GetPrim(), look, "physics")
    bind(system.GetPrim(), look)
    particleUtils.add_physx_particle_isosurface(
        stage, system.GetPath(), enabled=True, grid_spacing=0.0016, surface_distance=0.0018,
    )
    count = round(volume_ml / (SPACING**3 * 1e6))
    if location == "cup":
        cx, cy = cup_xy
        profile = ((CUP_FLOOR, dimensions.radius), (dimensions.height, dimensions.radius))
        origin_z = 0
        seed_spacing = 0.00265
    else:
        cx, cy = BOTTLE_X, 0
        profile = BOTTLE_PROFILE
        origin_z = bottle_z
        seed_spacing = SPACING
    heights, radii = np.asarray(profile).T
    xy = np.arange(-12, 13) * seed_spacing
    candidates = sorted((math.hypot(x, y), x, y) for x in xy for y in xy)
    points = []
    clearance = 0.0025
    for z in np.arange(heights[0] + clearance, heights[-1] - clearance, seed_spacing):
        radius = np.interp(z, heights, radii) - clearance
        points.extend(Gf.Vec3f(cx + x, cy + y, origin_z + z) for r, x, y in candidates if r < radius)
        if len(points) >= count:
            break
    if len(points) < count:
        raise ValueError(f"{volume_ml:g} mL does not fit in the initial particle cavity")
    points = points[:count]
    result = particleUtils.add_physx_particleset_points(
        stage, WATER, points, [Gf.Vec3f(0)] * count, [SPACING] * count,
        system.GetPath(), True, True, 0, volume_ml / (1000 * count), 1000.0,
    )
    result.CreateDisplayColorAttr(Vt.Vec3fArray([Gf.Vec3f(0.015, 0.16, 0.78)]))
    bind(result.GetPrim(), look)
    return count


def rigid_beads(stage, liquid_ml, bottle_z, surface):
    """Use ordinary rigid contacts for the granular load-transfer trial."""
    radius = 0.0023
    # Start with a small clearance so the packed initial state settles under gravity.
    lattice_radius = radius * 1.03
    diameter = lattice_radius * 2
    row_height = math.sqrt(3) * lattice_radius
    layer_height = math.sqrt(8 / 3) * lattice_radius
    volume_per_bead_ml = 4 / 3 * math.pi * radius**3 * 1e6 / 0.65
    count = round(liquid_ml / volume_per_bead_ml)
    points = []
    heights, radii = np.asarray(BOTTLE_PROFILE).T
    for layer, z in enumerate(np.arange(heights[0] + radius, heights[-1] - radius, layer_height)):
        cavity_radius = np.interp(z, heights, radii) * math.cos(math.pi / SIDES) - radius
        for row in range(-7, 8):
            y = (row + (layer % 2) / 3) * row_height
            for col in range(-7, 8):
                x = (col + ((row + layer) % 2) / 2) * diameter
                if math.hypot(x, y) < cavity_radius:
                    points.append(Gf.Vec3f(BOTTLE_X + x, y, bottle_z + z))
    if len(points) < count:
        raise ValueError(f"{liquid_ml:g} mL of beads does not fit in the bottle")
    instance = UsdGeom.PointInstancer.Define(stage, WATER)
    bead = UsdGeom.Sphere.Define(stage, WATER + "/Bead")
    bead.CreateRadiusAttr(radius)
    rigid(bead.GetPrim(), liquid_ml / (1000 * count))
    body = PhysxSchema.PhysxRigidBodyAPI.Apply(bead.GetPrim())
    body.CreateEnableCCDAttr(True)
    body.CreateMaxDepenetrationVelocityAttr(0.60)
    collider(bead.GetPrim(), surface)
    physx = PhysxSchema.PhysxCollisionAPI(bead.GetPrim())
    physx.GetContactOffsetAttr().Set(0.0004)
    bind(bead.GetPrim(), material(stage, "Beads", (0.015, 0.16, 0.78)))
    instance.CreatePrototypesRel().SetTargets([bead.GetPath()])
    instance.CreateProtoIndicesAttr([0] * count)
    instance.CreatePositionsAttr(points[:count])
    instance.CreateOrientationsAttr([Gf.Quath(1)] * count)
    return count


def author(stage, liquid_location="bottle", liquid_ml=WATER_ML, driven_fixture=True, beads=False,
           dimensions=DEFAULT_CUP):
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    stage.SetTimeCodesPerSecond(60)
    stage.SetStartTimeCode(0)
    stage.SetEndTimeCode(3600)
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/World").GetPrim())
    physics = UsdPhysics.Scene.Define(stage, PHYSICS)
    physics.CreateGravityDirectionAttr(Gf.Vec3f(0, 0, -1))
    physics.CreateGravityMagnitudeAttr(9.81)
    settings = PhysxSchema.PhysxSceneAPI.Apply(physics.GetPrim())
    settings.CreateEnableGPUDynamicsAttr(True)
    settings.CreateBroadphaseTypeAttr("GPU")
    settings.CreateTimeStepsPerSecondAttr(HZ)
    settings.CreateEnableCCDAttr(True)

    surface = UsdShade.Material.Define(stage, "/World/Looks/Contact")
    friction = UsdPhysics.MaterialAPI.Apply(surface.GetPrim())
    friction.CreateStaticFrictionAttr(0.65)
    friction.CreateDynamicFrictionAttr(0.55)
    table = material(stage, "Table", (0.23, 0.25, 0.27))
    material(stage, "Cup", (0.82, 0.88, 0.88))
    plastic = material(stage, "Bottle", (0.47, 0.65, 0.66), opacity=0.42)
    box(stage, "/World/Table", (0.045, 0, -0.025), (0.83, 0.65, 0.05), table, surface)
    cup_xy = (0.020, 0) if driven_fixture else (CUP_X, CUP_Y)
    pose(stage, CUP, (*cup_xy, 0))
    resize_cup(stage, dimensions)

    bottle_z = BOTTLE_Z if driven_fixture else BOTTLE_BASE_BELOW_ORIGIN
    bottle = pose(stage, BOTTLE, (BOTTLE_X, 0, bottle_z))
    rigid(bottle, BOTTLE_MASS)
    bottle_sdf(stage, surface)
    bottle_visual(stage, plastic)
    if driven_fixture:
        fixture(stage, bottle)

    camera = UsdGeom.Camera.Define(stage, TASK_CAMERA)
    camera.MakeMatrixXform().Set(Gf.Matrix4d().SetLookAt(
        Gf.Vec3d(0.21, -0.075, 0.59), Gf.Vec3d(-0.065, 0, 0.06), Gf.Vec3d(0, 0, 1)
    ).GetInverse())
    camera.CreateFocalLengthAttr(32)
    camera.CreateHorizontalApertureAttr(20.955)
    camera.CreateVerticalApertureAttr(20.955 * 0.75)
    camera.CreateClippingRangeAttr(Gf.Vec2f(0.02, 10))
    dome = UsdLux.DomeLight.Define(stage, "/World/Light")
    dome.CreateIntensityAttr(750)
    spot = UsdLux.DistantLight.Define(stage, "/World/Key")
    spot.CreateIntensityAttr(1400)
    spot.AddRotateXYZOp().Set(Gf.Vec3f(31, -20, -15))

    if not liquid_ml:
        return 0
    if beads:
        grain_surface = UsdShade.Material.Define(stage, "/World/Looks/BeadContact")
        contact = UsdPhysics.MaterialAPI.Apply(grain_surface.GetPrim())
        contact.CreateStaticFrictionAttr(0.08)
        contact.CreateDynamicFrictionAttr(0.05)
        return rigid_beads(stage, liquid_ml, bottle_z, grain_surface)
    return water_particles(stage, liquid_location, liquid_ml, bottle_z, cup_xy, dimensions)
