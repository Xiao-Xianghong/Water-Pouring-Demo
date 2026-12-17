"""Mount the PiPER and plan the bottle manipulation."""

import math
import os
from pathlib import Path
import sys

import numpy as np
from pxr import Gf, PhysxSchema, UsdGeom, UsdPhysics, UsdShade
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from water_scene import WATER, box, material

ARM_BASE = (-0.450, 0, -0.100)
GRASP_DEPTH = 0.014  # Place the bottle between the pads, behind the nominal TCP.
# Shorten the free jet and aim upstream by its typical horizontal travel.
POUR_GAP_M = 0.065
POUR_OFFSET_M = 0.022

PROJECT = Path(__file__).resolve().parents[2]
shared = str(PROJECT / "scripts")
sys.path.insert(0, shared)
try:
    from piper_support import ARM, ARM_MAX_RATE, Kinematics, PiperSimBridge, apply_wrist_materials
finally:
    sys.path.remove(shared)


def mount(stage, scene_dir):
    asset = PROJECT / "assets/piper_girpper_D435/piper_girpper_D435.usd"
    robot = UsdGeom.Xform.Define(stage, ARM)
    robot.GetPrim().GetReferences().AddReference(os.path.relpath(asset, scene_dir))
    mount_op = robot.AddTranslateOp(opSuffix="mount")
    mount_op.Set(Gf.Vec3d(*ARM_BASE))
    robot.SetXformOpOrder([mount_op])
    joint = UsdPhysics.FixedJoint(stage.GetPrimAtPath(ARM + "/root_joint"))
    joint.CreateLocalPos0Attr(Gf.Vec3f(*ARM_BASE))
    stage.OverridePrim(ARM + "/world/visuals").SetActive(False)
    for prim in robot.GetPrim().GetChildren():
        if prim.GetTypeName() in ("OmniGraph", "Plane", "PhysicsScene") or prim.GetName() == "GroundPlane":
            stage.OverridePrim(prim.GetPath()).SetActive(False)
    apply_wrist_materials(stage)
    stand = material(stage, "ArmStand", (0.16, 0.19, 0.22))
    surface = UsdShade.Material.Get(stage, "/World/Looks/Contact")
    stand_height = ARM_BASE[2] + 0.7
    box(stage, "/World/ArmStand", (*ARM_BASE[:2], ARM_BASE[2] - stand_height / 2),
        (0.14, 0.19, stand_height), stand, surface)
    pads = UsdShade.Material.Define(stage, "/World/Looks/Pads")
    contact = UsdPhysics.MaterialAPI.Apply(pads.GetPrim())
    contact.CreateStaticFrictionAttr(0.85)
    contact.CreateDynamicFrictionAttr(0.70)
    for name in ("gripper_link1", "gripper_link2"):
        prim = stage.GetPrimAtPath(ARM + "/" + name)
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(
            pads, bindingStrength=UsdShade.Tokens.strongerThanDescendants, materialPurpose="physics",
        )
    fluid = stage.GetPrimAtPath(WATER)
    if fluid and fluid.HasAPI(PhysxSchema.PhysxParticleSetAPI):
        # The thin bottle wall separates the grasp contacts from the fluid.
        # The particle contact margin otherwise overlaps the fingers through that wall.
        links = [prim.GetPath() for prim in robot.GetPrim().GetChildren()
                 if prim.HasAPI(UsdPhysics.RigidBodyAPI)]
        UsdPhysics.FilteredPairsAPI.Apply(fluid).CreateFilteredPairsRel().SetTargets(links)


def plan_pickup(kinematics, grasp_center, cup_rim, half_height):
    """Approach the observed bottle midpoint with the jaws parallel to the table."""
    seed = np.deg2rad([0, 50, -65, 0, 50, -90])
    heading = Rotation.from_euler("y", 90, degrees=True).as_matrix()

    def solve(pos, orient, q):
        def error(angles):
            actual, rotation, _ = kinematics.pose(angles)
            angular = Rotation.from_matrix(orient @ rotation.T).as_rotvec()
            return np.r_[actual - pos, 0.15 * angular]

        solved = least_squares(error, q.clip(kinematics.lower, kinematics.upper),
                               bounds=(kinematics.lower, kinematics.upper), max_nfev=90).x
        residual = error(solved)
        pos_error = np.linalg.norm(residual[:3])
        rot_error = np.linalg.norm(residual[3:]) / 0.15
        if pos_error > 0.003 or rot_error > 0.04:
            raise RuntimeError(f"PiPER target {np.round(pos, 3)} unreachable: {pos_error:.3f} m, {rot_error:.3f} rad")
        return solved

    grasp = grasp_center + GRASP_DEPTH * heading[:, 2]
    approach = grasp - 0.046 * heading[:, 2]
    lift = np.array([*grasp[:2], max(grasp[2] + 0.085, cup_rim[2] + half_height + 0.035)])
    targets = [approach, grasp, lift]
    motion = []
    try:
        q = solve(approach, heading, seed)
    except RuntimeError:
        # Near the base the original seed can converge to a joint limit.
        # Start from a horizontal wrist and keep the same Cartesian target.
        q = solve(approach, heading, np.deg2rad([0, 60, -5, 0, -50, 0]))
    motion.append([q])
    for start, end in zip(targets, targets[1:]):
        section = []
        for pos in np.linspace(start, end, math.ceil(np.linalg.norm(end - start) / 0.01) + 1)[1:]:
            q = solve(pos, heading, q)
            section.append(q)
        motion.append(section)
    return motion


def plan_pour(kinematics, joints, observation, spout_tool, axis_tool, max_angle):
    cup_rim = observation.cup_rim
    up = np.array([0.0, 0.0, 1.0])
    tilt_axis = np.array([-1.0 if cup_rim[1] >= 0 else 1.0, 0.0, 0.0])
    # Offset the mouth upstream of the flow's horizontal tilt direction.
    mouth_xy = cup_rim[:2] - POUR_OFFSET_M * np.cross(tilt_axis, up)[:2]
    tcp, tool, _ = kinematics.pose(joints)
    spout = tcp + tool @ spout_tool
    bottle_axis = tool @ axis_tool

    def mouth_for(axis):
        # Keep the lowest part of the bottle clear of the cup on the way into the pour.
        clearance = (observation.bottle_height * max(0, axis[2]) +
                     observation.bottle_radius * np.linalg.norm(axis[:2]))
        return np.array([*mouth_xy, cup_rim[2] + max(POUR_GAP_M, clearance + 0.025)])

    def solve_mouth(mouth, axis, seed):
        # The cylindrical bottle can rotate freely about its own axis.
        def residual(q):
            tcp, tool, _ = kinematics.pose(q)
            return np.r_[tcp + tool @ spout_tool - mouth, 0.15 * (tool @ axis_tool - axis)]
        result = least_squares(residual, seed, bounds=(kinematics.lower, kinematics.upper), max_nfev=90)
        error = residual(result.x)
        if np.linalg.norm(error[:3]) > 0.003 or np.linalg.norm(error[3:]) > 0.006:
            raise RuntimeError(f"PiPER cannot reach the requested spout pose at {np.round(mouth, 3)}")
        return result.x

    above_cup = mouth_for(up)
    align = []
    joint = joints.clip(kinematics.lower, kinematics.upper)
    for t in np.linspace(0, 1, 9)[1:]:
        axis = (1 - t) * bottle_axis + t * up
        joint = solve_mouth((1 - t) * spout + t * above_cup, axis / np.linalg.norm(axis), joint)
        align.append(joint)
    angles = np.linspace(0, max_angle, math.ceil(max_angle / 3) + 1)
    pour = [joint]
    for angle in angles[1:]:
        axis = Rotation.from_rotvec(math.radians(angle) * tilt_axis).apply(up)
        joint = solve_mouth(mouth_for(axis), axis, joint)
        pour.append(joint)
    return align, angles, np.asarray(pour)


def move_j(bridge, targets, dt=0.05):
    for waypoint in timed_waypoints(bridge.joint_angles(), targets, dt):
        bridge.arm_api.move_j(waypoint.tolist())
        bridge.apply_commands()
        yield


def timed_waypoints(joint, targets, dt=0.05):
    # Pace each segment below both the SDK joint limits and an 0.8 rad/s task rate.
    nominal = np.minimum(0.50 * ARM_MAX_RATE, 0.8)
    for target in targets:
        ticks = max(1, math.ceil(max(abs(target - joint) / nominal) / dt))
        yield from np.linspace(joint, target, ticks + 1)[1:]
        joint = target
