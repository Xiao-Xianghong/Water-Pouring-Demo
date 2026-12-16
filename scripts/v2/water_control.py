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
        while time - self.recent[0][0] > 0.32:
            self.recent.popleft()
        if len(self.recent) < 4:
            self.forecast = None
            return False
        times, fractions = np.asarray(self.recent).T
        middle = len(times) // 2
        before = float(np.median(fractions[:middle]))
        level = float(np.median(fractions[middle:]))
        rate = (level - before) / (times[middle:].mean() - times[:middle].mean())
        # Fraction per second already accounts for how quickly a small cup fills.
        # A fixed minimum fill before forecasting lets fast pours overflow.
        self.forecast = level + max(0.0, rate) * self.lag_s
        return self.forecast >= self.target
