"""Read a visible liquid surface through the cup opening using calibrated depth."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Level:
    fraction: float
    surface_z: float
    support_points: int


class CupLevel:
    """Measure the broad, nearly horizontal surface inside an observed upright cup."""

    bin_width = .0025

    def __init__(self, observation, intrinsics, world_from_optical, frame_shape):
        self.center = observation.cup_rim[:2]
        self.radius = observation.cup_radius
        self.rim_z = float(observation.cup_rim[2])
        self.base_z = float(observation.cup_base[2])
        if self.rim_z <= self.base_z:
            raise RuntimeError("Observed cup rim is not above the support plane")
        self.origin = world_from_optical[:3, 3]
        self.rotation = world_from_optical[:3, :3]
        self.intrinsics = intrinsics
        angles = np.linspace(0, 2 * np.pi, 25)
        circle = self.center + self.radius * np.column_stack((np.cos(angles), np.sin(angles)))
        limits = np.vstack([np.column_stack((circle, np.full(len(angles), z)))
                            for z in (self.base_z, self.rim_z)])
        uv = self.project(limits)
        left, top = np.maximum(np.floor(uv.min(axis=0)).astype(int) - 4, 0)
        right, bottom = np.minimum(np.ceil(uv.max(axis=0)).astype(int) + 5, frame_shape[::-1])
        if right - left < 12 or bottom - top < 12:
            raise RuntimeError("Observed cup opening projects outside the RGB-D camera")
        self.crop = (int(left), int(top), int(right), int(bottom))
        rows, cols = np.mgrid[top:bottom, left:right]
        uv1 = np.stack((cols, rows, np.ones_like(cols)), axis=-1)
        self.rays = uv1 @ np.linalg.inv(intrinsics).T @ self.rotation.T
        self.mask = np.zeros(rows.shape, dtype=bool)
        self.edges = np.arange(self.base_z - .0075, self.rim_z + .0075, self.bin_width)
        rim_u, rim_v = uv[len(circle):].T
        opening_px = abs(rim_u @ np.roll(rim_v, 1) - rim_v @ np.roll(rim_u, 1)) / 2
        # Use the observed opening's size even when there is no empty-floor sample.
        # A streak of incoming water can otherwise look like a small plane at the lip.
        self.min_support = max(30, round(.15 * opening_px))

    def refine_empty(self, depth):
        empty = self._surface(depth, ceiling=self.base_z + .012)
        if empty is None or empty[1] < self.min_support:
            return False
        bottom, support = empty
        if bottom >= self.rim_z:
            return False
        self.base_z = max(self.base_z, bottom)
        self.min_support = max(self.min_support, round(.25 * support))
        return True

    def project(self, world):
        xyz = (world - self.origin) @ self.rotation
        uv = xyz @ self.intrinsics.T
        return uv[:, :2] / uv[:, 2:3]

    def _surface(self, depth, ceiling):
        left, top, right, bottom = self.crop
        samples = np.squeeze(depth)[top:bottom, left:right]
        valid = np.isfinite(samples) & (samples > 0)
        points = self.origin + self.rays * np.where(valid, samples, 0)[..., None]
        z = points[..., 2]
        inside = np.linalg.norm(points[..., :2] - self.center, axis=-1) < .78 * self.radius
        candidates = valid & inside & (z >= self.edges[0]) & (z <= ceiling)
        self.mask.fill(False)
        if candidates.sum() < 30:
            return None
        counts, _ = np.histogram(z[candidates], self.edges)
        # A broad plane produces a peak in height. The stream and the cup wall span heights.
        peak = np.convolve(counts, np.ones(3), mode="same").argmax()
        self.mask = candidates & (z >= self.edges[max(0, peak - 1)]) & (
            z < self.edges[min(peak + 2, len(self.edges) - 1)]
        )
        if not self.mask.any():
            return None
        return float(np.median(z[self.mask])), int(self.mask.sum())

    def read(self, depth):
        surface = self._surface(depth, ceiling=self.rim_z + .002)
        if surface is None or surface[1] < self.min_support:
            return None
        z, support = surface
        fraction = np.clip((z - self.base_z) / (self.rim_z - self.base_z), 0, 1)
        return Level(float(fraction), z, support)
