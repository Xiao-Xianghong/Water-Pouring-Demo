"""Measure the PET receiver through its side using the same calibrated camera."""
import numpy as np
from water_vision import CupLevel, Level


def observe(camera, masks, pet):
    if pet:
        # DINO returns two water bottles. The tall source and mini receiver
        # are distinguished by their measured top elevations.
        depth = camera.last_frame[1].squeeze()

        def height(mask):
            v, u = np.where(mask & np.isfinite(depth))
            rays = np.stack((u, v, np.ones_like(u)), 1) @ np.linalg.inv(camera.intrinsics).T
            return np.quantile((rays @ camera.world_from_optical[2, :3]) * depth[v, u], 0.985)

        if height(masks["cup"]) > height(masks["bottle"]):
            masks["bottle"], masks["cup"] = masks["cup"], masks["bottle"]
    return camera.fit(masks)


def level_sensor(camera, observation, pet):
    args = (observation, camera.intrinsics, camera.world_from_optical)
    if pet:
        return BottleLevel(*args, *camera.last_frame)
    return CupLevel(*args, camera.last_frame[0].shape[:2])


class BottleLevel(CupLevel):
    def __init__(self, observation, intrinsics, world_from_optical, rgb, depth):
        super().__init__(observation, intrinsics, world_from_optical, rgb.shape[:2])
        # Reconstruct a profile from the empty receiver. A narrow neck makes
        # height fraction unsuitable as a volume fraction.
        rows, cols = np.indices(rgb.shape[:2])
        rays = np.stack((cols, rows, np.ones_like(cols)), -1) @ np.linalg.inv(intrinsics).T
        points = self.origin + (rays @ self.rotation.T) * depth.squeeze()[..., None]
        distance = np.linalg.norm(points[..., :2] - self.center, axis=-1)
        height = self.rim_z - self.base_z
        valid = (distance < height / 3) & (points[..., 2] > self.base_z + 0.004)
        z, r = points[valid, 2], distance[valid]
        levels = np.linspace(self.base_z, self.rim_z, 33)
        widths = [
            np.median(r[np.abs(z - h) < height / 64]) if np.any(np.abs(z - h) < height / 64) else np.nan
            for h in levels
        ]
        ok = np.isfinite(widths)
        if ok.sum() < 8:
            raise RuntimeError("Insufficient bottle profile in RGB-D")
        self.z = np.linspace(self.base_z, self.rim_z, round(height * 1000))
        radii = np.interp(self.z, levels[ok], np.asarray(widths)[ok])
        volume = np.cumsum(radii ** 2)
        self.fractions = volume / volume[-1]
        body = np.median(radii[: len(radii) // 2])
        away = self.center - self.origin[:2]
        away /= np.linalg.norm(away)
        lateral = np.array([-away[1], away[0]])
        # Look on both sides of the stream. Project the far edge of each
        # horizontal section, which appears highest in an oblique view.
        a = np.linspace(0.65, 1.1, 21)
        angles = np.r_[-a, a]
        directions = np.cos(angles[:, None]) * away + np.sin(angles[:, None]) * lateral
        xy = self.center + 0.74 * body * directions
        rings = np.empty((len(self.z), len(xy), 3))
        rings[:, :, :2] = xy
        rings[:, :, 2] = self.z[:, None]
        pixels = self.project(rings.reshape(-1, 3)).reshape(*rings.shape[:2], 2)
        self.u, self.v = np.rint(pixels).astype(int).transpose(2, 0, 1)
        h, w = rgb.shape[:2]
        if self.u.min() < 0 or self.u.max() >= w or self.v.min() < 0 or self.v.max() >= h:
            raise RuntimeError("Bottle outside the camera image")
        self.crop = (
            max(0, self.u.min() - 30),
            max(0, self.v.min() - 10),
            min(w, self.u.max() + 31),
            min(h, self.v.max() + 95),
        )
        left, top, right, bottom = self.crop
        self.mask = np.zeros((bottom - top, right - left), dtype=bool)
        self.empty = self.chroma(rgb)

    def refine_empty(self, depth):
        return False

    def chroma(self, rgb):
        pixels = rgb[self.v, self.u, :3].astype(float)
        return pixels / np.maximum(1, pixels.sum(axis=2, keepdims=True))

    def read(self, rgb):
        delta = np.linalg.norm(self.chroma(rgb) - self.empty, axis=2)
        changed = delta > 0.045
        self.mask.fill(False)
        # A filling bottle changes continuously from the base up. Ignore the
        # disconnected stream above it and the narrow neck.
        support = np.convolve(changed.mean(axis=1), np.ones(9) / 9, mode="same")
        gaps = np.flatnonzero(support[6:] < 0.45)
        i = 6 + int(gaps[0]) if len(gaps) else len(support) - 1
        if i == 6:
            return None
        left, top, _, _ = self.crop
        self.mask[self.v[i] - top, self.u[i] - left] = True
        return Level(float(self.fractions[i]), float(self.z[i]), int(changed[i - 1].sum()))
