"""Pour control driven by timestamped liquid-height observations."""

from collections import deque

import numpy as np


class PourStop:
    def __init__(self, target=0.90, lag_s=0.30):
        self.target = target
        self.lag_s = lag_s
        self.recent = deque()
        self.forecast = None

    def update(self, time, fraction):
        self.recent.append((time, fraction))
        while time - self.recent[0][0] > 0.42:
            self.recent.popleft()
        if len(self.recent) < 4:
            self.forecast = None
            return False
        times, fractions = np.asarray(self.recent).T
        middle = len(times) // 2
        before = float(np.median(fractions[:middle]))
        level = float(np.median(fractions[middle:]))
        rate = (level - before) / (times[middle:].mean() - times[:middle].mean())
        # A splash can enter the image above the bulk liquid; require a sustained high reading.
        self.forecast = level + max(0.0, rate) * self.lag_s
        return level >= self.target or (level >= self.target - 0.13 and self.forecast >= self.target)
