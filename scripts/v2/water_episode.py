"""PiPER motion shared by the Isaac Sim viewport and standalone runner."""

import numpy as np

from water_control import PourStop
from water_piper import move_j, plan_pickup, plan_pour, timed_waypoints

CONTROL_HZ = 20
OPEN_WIDTH = 0.075
CLOSE_RATE = 0.020
GRIP_FORCE = 6.0


def run_motion(bridge, kinematics, observation, dry=False, on_decision=None):
    tick = 0
    half_height = observation.bottle_height / 2
    grasp_center = observation.bottle_base + half_height * observation.bottle_axis
    if observation.grasp_width >= OPEN_WIDTH:
        raise RuntimeError(f"Estimated bottle width {observation.grasp_width:.3f} m exceeds gripper opening")
    motion = plan_pickup(kinematics, grasp_center, observation.cup_rim, half_height)

    def hold(phase, duration):
        nonlocal tick
        for _ in range(round(duration * CONTROL_HZ)):
            yield phase
            tick += 1

    def move(phase, path):
        nonlocal tick
        for _ in move_j(bridge, path):
            yield phase
            tick += 1

    bridge.gripper_api.move_gripper_m(value=OPEN_WIDTH, force=GRIP_FORCE)
    bridge.apply_commands()
    yield from hold("settle", 0.6)
    yield from move("approach", motion[0])
    yield from move("grasp_pose", motion[1])
    yield from hold("preclose", 0.35)
    open_width = bridge.gripper_width()
    target = observation.grasp_width - 0.006
    increments = max(1, int(np.ceil((open_width - target) * CONTROL_HZ / CLOSE_RATE)))
    for width in np.linspace(open_width, target, increments + 1)[1:]:
        bridge.gripper_api.move_gripper_m(value=float(width), force=GRIP_FORCE)
        bridge.apply_commands()
        yield from hold("close", 1 / CONTROL_HZ)
    yield from hold("close", 0.35)
    if not target + 0.0015 < bridge.gripper_width() < observation.grasp_width + 0.012:
        raise RuntimeError(f"Gripper feedback indicates no grasp: {bridge.gripper_width():.3f} m")
    # The only bottle observation preceded the grasp. Assume an upright rigid grasp at closure.
    up = np.array([0.0, 0.0, 1.0])
    tcp, tool, _ = kinematics.pose(bridge.joint_angles())
    spout_tool = tool.T @ (grasp_center + half_height * up - tcp)
    axis_tool = tool.T @ up
    yield from move("lift", motion[2])
    # Limit the peak flow for smaller cups. Use only measured dimensions.
    cup_height = observation.cup_rim[2] - observation.cup_base[2]
    capacity_ml = np.pi * observation.cup_radius**2 * cup_height * 1e6
    max_angle = float(np.clip(86 + 0.085 * capacity_ml, 92, 108))
    align, angles, pour = plan_pour(
        kinematics, bridge.joint_angles(), observation, spout_tool, axis_tool, max_angle,
    )
    yield from move("align_spout", align)
    yield from hold("prepour", 0.25)
    # Deep pours leave less water in the bottle, so flow decays faster on return.
    # Shorten the forecast progressively over the final three degrees of tilt.
    lag_s = 0.45 - 0.05 * max(0.0, max_angle - 105.0)
    print(f"PIPER_POUR_PATH_READY tilt_deg={angles[-1]:.2f} forecast_s={lag_s:.3f}", flush=True)
    stop = PourStop(target=0.84, lag_s=lag_s)
    stop_reason = "dry run" if dry else "pour time limit"
    last_seen = None
    commanded = [bridge.joint_angles()]
    if not dry:
        targets = list(timed_waypoints(commanded[0], pour[1:]))
        for index in range(len(targets) + 65):
            if index < len(targets):
                waypoint = targets[index]
                bridge.arm_api.move_j(waypoint.tolist())
                bridge.apply_commands()
                commanded.append(waypoint)
            level = yield "pour"
            tick += 1
            if level is not None:
                last_seen = (tick - 1) / CONTROL_HZ
                triggered = stop.update(last_seen, level.fraction)
                if on_decision is not None:
                    on_decision(last_seen, stop.forecast, stop.target, triggered)
                if triggered:
                    stop_reason = "RGB-D fill forecast"
                    break
            # A tall cup can hide the first part of the rising liquid surface.
            # The pour time limit still applies while waiting for the first reading.
            if last_seen is not None and tick / CONTROL_HZ - last_seen > 0.55:
                stop_reason = "lost cup observation"
                break
        if last_seen is None:
            stop_reason = "no visible cup liquid level"
    else:
        yield from move("dry_tilt", pour[1:])
        commanded = list(pour)
    print(f"PIPER_RETURN reason={stop_reason}", flush=True)
    yield from move("return", commanded[-2::-1] if len(commanded) > 1 else commanded)
    yield from hold("settled", 1.5)
    return stop_reason
