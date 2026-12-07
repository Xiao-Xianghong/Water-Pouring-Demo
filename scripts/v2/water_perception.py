"""Estimate bottle and cup geometry from segmented, calibrated RGB-D."""

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import binary_erosion
from scipy.optimize import least_squares


@dataclass(frozen=True)
class PickupObservation:
    bottle_base: np.ndarray
    bottle_axis: np.ndarray
    bottle_height: float
    grasp_width: float
    bottle_radius: float
    cup_rim: np.ndarray
    cup_radius: float
    cup_base: np.ndarray


def _circle(xy):
    if len(xy) < 25:
        raise RuntimeError("Insufficient depth to fit a circular cross section")
    origin = np.mean(xy, axis=0)
    xy = xy - origin
    linear = np.column_stack((2 * xy, np.ones(len(xy))))
    x, y, offset = np.linalg.lstsq(linear, np.sum(xy**2, axis=1), rcond=None)[0]
    radius = np.sqrt(max(0.0, offset + x**2 + y**2))

    def residual(params):
        return np.linalg.norm(xy - params[:2], axis=1) - params[2]

    fit = least_squares(residual, [x, y, radius], loss="soft_l1", f_scale=.0015)
    if fit.x[2] <= 0 or np.median(np.abs(fit.fun)) > .004:
        raise RuntimeError("No consistent circular cross section in the segmented depth")
    return fit.x[:2] + origin, float(fit.x[2])


def locate(optical_depth, intrinsics, world_from_optical, masks):
    depth = np.asarray(optical_depth).reshape(masks["bottle"].shape)
    overlap = np.count_nonzero(masks["bottle"] & masks["cup"])
    if overlap > .6 * min(np.count_nonzero(masks["bottle"]), np.count_nonzero(masks["cup"])):
        raise RuntimeError("DINO/SAM bottle and cup masks refer to the same image region")
    valid = np.isfinite(depth) & (depth > 0)
    inverse = np.linalg.inv(intrinsics)

    def cloud(mask):
        rows, cols = np.nonzero(mask & valid)
        rays = np.column_stack((cols, rows, np.ones(len(rows)))) @ inverse.T
        return (rays * depth[rows, cols, None]) @ world_from_optical[:3, :3].T + world_from_optical[:3, 3]

    # Isolate the dominant horizontal surface outside the instance masks. World
    # vertical is part of the robot/camera calibration; surface elevation is measured.
    background = cloud(~(masks["bottle"] | masks["cup"]))[::8]
    if len(background) < 100:
        raise RuntimeError("Insufficient background depth to locate the support plane")
    z = background[:, 2]
    bins, edges = np.histogram(z, bins=np.arange(z.min(), z.max() + .004, .004))
    mode = edges[bins.argmax()] + .002
    surface = background[np.abs(z - mode) < .004]
    plane = np.linalg.lstsq(np.column_stack((surface[:, :2], np.ones(len(surface)))),
                            surface[:, 2], rcond=None)[0]
    normal = np.array([-plane[0], -plane[1], 1.0])

    def object_cloud(name):
        points = cloud(binary_erosion(masks[name]))
        heights = points @ normal - plane[2]
        # Reject rays that land on the measured tabletop through a contour.
        keep = heights > .003
        if keep.sum() < 60:
            raise RuntimeError(f"Insufficient {name} surface depth above the observed tabletop")
        return points[keep], heights[keep]

    bottle, h = object_cloud("bottle")
    span = np.quantile(h, .98)
    midpoints = span * np.linspace(.32, .72, 5)
    slices = []
    for height in midpoints:
        band = bottle[np.abs(h - height) < .037 * span]
        center, radius = _circle(band[:, :2])
        slices.append((*center, np.median(band[:, 2]), radius))
    slices = np.asarray(slices)
    coeff = np.linalg.lstsq(np.column_stack((slices[:, 2], np.ones(len(slices)))),
                            slices[:, :2], rcond=None)[0]
    axis = np.array([*coeff[0], 1.0])
    axis /= np.linalg.norm(axis)
    intercept = np.array([*coeff[1], 0.0])
    base = intercept + (plane[2] - intercept @ normal) / (axis @ normal) * axis
    axial = (bottle - base) @ axis
    radial = np.linalg.norm(bottle - base - axial[:, None] * axis, axis=1)
    body_radius = float(np.median(slices[:, 3]))
    height = float(np.quantile(axial[radial < 1.45 * body_radius], .995))
    mid_band = bottle[np.abs(axial - height / 2) < .037 * height]
    _, grasp_radius = _circle(mid_band[:, :2])
    envelope = float(np.quantile(radial[radial < 1.45 * body_radius], .95))

    cup, h = object_cloud("cup")
    rim = cup[h > np.quantile(h, .85)]
    cup_xy, radius = _circle(rim[:, :2])
    center = np.array([*cup_xy, np.quantile(cup[:, 2], .99)])
    # The upright cup rests on the support plane estimated from this frame.
    base_z = plane[:2] @ cup_xy + plane[2]
    return PickupObservation(base, axis, height, 2 * grasp_radius, envelope,
                             center, radius, np.array([*cup_xy, base_z]))


def camera_calibration(stage, path, camera):
    from pxr import UsdGeom

    transform = UsdGeom.XformCache().GetLocalToWorldTransform(stage.GetPrimAtPath(path))
    intrinsics = np.asarray(camera.get_intrinsics_matrix())
    return intrinsics, np.asarray(transform).T @ np.diag([1, -1, -1, 1])


class TaskCamera:
    def __init__(self, stage):
        from isaacsim.sensors.camera import Camera
        from water_scene import TASK_CAMERA

        self.camera = Camera(TASK_CAMERA, resolution=(640, 480), frequency=-1)
        self.camera.initialize()
        self.camera.add_distance_to_image_plane_to_frame()
        self.intrinsics, self.world_from_optical = camera_calibration(stage, TASK_CAMERA, self.camera)
        self.last_frame = None

    def capture(self):
        frame = self.camera.get_current_frame()
        rgba = frame.get("rgba", frame.get("rgb"))
        depth = frame.get("distance_to_image_plane")
        if rgba is None or depth is None or rgba.size == 0 or depth.size != 640 * 480:
            return False
        self.last_frame = (np.array(rgba), np.array(depth))
        return True

    def fit(self, masks):
        return locate(self.last_frame[1], self.intrinsics, self.world_from_optical, masks)

    def close(self):
        self.camera.destroy()
