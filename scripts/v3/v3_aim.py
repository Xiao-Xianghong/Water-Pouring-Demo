import math
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


def plan_pour(kinematics, joints, observation, spout_tool, axis_tool, max_angle):
    cup_rim = observation.cup_rim
    up = np.array([0.0, 0.0, 1.0])
    tilt_axis = np.array([-1.0 if cup_rim[1] >= 0 else 1.0, 0.0, 0.0])
    # Offset the mouth upstream of the flow's horizontal tilt direction.
    mouth_xy = cup_rim[:2] - 0.014 * np.cross(tilt_axis, up)[:2]
    tcp, tool, _ = kinematics.pose(joints)
    spout = tcp + tool @ spout_tool
    bottle_axis = tool @ axis_tool

    def mouth_for(axis):
        # Keep the lowest part of the bottle clear of the cup on the way into the pour.
        clearance = observation.bottle_height * max(0, axis[2]) + observation.bottle_radius * np.linalg.norm(
            axis[:2]
        )
        return np.array([*mouth_xy, cup_rim[2] + max(0.045, clearance + 0.012)])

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
