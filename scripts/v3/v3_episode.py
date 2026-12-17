"""PiPER motion shared by the Isaac Sim viewport and standalone runner."""

import numpy as np

from water_piper import move_j, plan_pickup, timed_waypoints
from v3_aim import plan_pour

CONTROL_HZ = 20
FILL_STOP = "visual fill"
OPEN_WIDTH = 0.075
CLOSE_RATE = 0.020
GRIP_FORCE = 6.0


class FillStop:
    """Use only elapsed time and the visually estimated fraction of capacity."""

    window = CONTROL_HZ // 2
    headroom_s = 1.0

    def __init__(self):
        self.readings = []
        self.mean = None
        self.target = 0.78

    def update(self, time, fraction):
        # Exclude the floor and the initial trickle. Fit the rise to reduce the effect
        # of short spikes from splashes and reflections.
        if fraction < 0.25:
            return False
        self.readings.append((time, fraction))
        times, fractions = np.asarray(self.readings).T
        self.mean = float(np.mean(fractions[-self.window:]))
        if len(self.readings) < self.window:
            return False
        rate = np.polyfit(times, fractions, 1)[0]
        self.target = min(0.78, 1.0 - max(0.0, rate) * self.headroom_s)
        return self.mean >= self.target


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
    align, angles, pour = plan_pour(
        kinematics, bridge.joint_angles(), observation, spout_tool, axis_tool, 110.0
    )
    yield from move("align_spout", align)
    yield from hold("prepour", 0.25)
    stop = FillStop()
    print(f"PIPER_POUR_PATH_READY tilt_deg={angles[-1]:.2f}", flush=True)
    stop_reason = "dry run" if dry else "pour time limit"
    last_seen = None
    targets = []
    for start, end, angle in zip(pour, pour[1:], angles[1:]):
        segment = list(timed_waypoints(start, [end]))
        if angle > 80:
            # Keep the stream narrow by limiting tilt to 6 degrees per second.
            ticks = max(len(segment), round(angles[1] * CONTROL_HZ / 6))
            segment = np.linspace(start, end, ticks + 1)[1:]
        targets.extend(segment)
    if not dry:
        for index in range(len(targets) + 65):
            if index < len(targets):
                waypoint = targets[index]
                bridge.arm_api.move_j(waypoint.tolist())
                bridge.apply_commands()
            level = yield "pour"
            tick += 1
            if level is not None:
                last_seen = (tick - 1) / CONTROL_HZ
                triggered = stop.update(last_seen, level.fraction)
                if on_decision is not None and stop.mean is not None:
                    on_decision(last_seen, stop.mean, stop.target, triggered)
                if triggered:
                    stop_reason = FILL_STOP
                    break
            # A tall cup can hide the first part of the rising liquid surface.
            # The pour time limit still applies while waiting for the first reading.
            if last_seen is not None and tick / CONTROL_HZ - last_seen > 0.55:
                stop_reason = "lost receiver observation"
                break
        if last_seen is None:
            stop_reason = "no visible liquid level"
        closest = np.linalg.norm(pour - waypoint, axis=1).argmin()
    else:
        for waypoint in targets:
            bridge.arm_api.move_j(waypoint.tolist())
            bridge.apply_commands()
            yield "dry_tilt"
        closest = len(pour) - 1
    print(f"PIPER_RETURN reason={stop_reason}", flush=True)
    yield from move("return", pour[:closest][::-1])
    yield from hold("settled", 1.5)
    return stop_reason
