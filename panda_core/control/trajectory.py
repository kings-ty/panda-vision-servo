"""Joint-space cosine segments whose duration keeps the TCP under a speed limit."""
from dataclasses import dataclass

import numpy as np

from .ik import ArmIK


def cosine(a: float) -> float:
    return 0.5 * (1 - np.cos(np.pi * min(max(a, 0.0), 1.0)))


@dataclass(frozen=True)
class Segment:
    q0: np.ndarray
    q1: np.ndarray
    grip0: float
    grip1: float
    duration: float       # s
    v_limit: float        # m/s, the TCP speed this segment was planned for

    def at(self, t: float) -> tuple[np.ndarray, float]:
        s = cosine(t / self.duration) if self.duration > 0 else 1.0
        return self.q0 + s * (self.q1 - self.q0), self.grip0 + s * (self.grip1 - self.grip0)


def peak_tcp_speed(ik: ArmIK, q0, q1, duration: float, n: int = 200) -> float:
    """Largest TCP speed along the cosine segment, by finite differences."""
    ts = np.linspace(0, duration, n + 1)
    ps = np.array([ik.fk(q0 + cosine(t / duration) * (q1 - q0))[0] for t in ts])
    return float(np.max(np.linalg.norm(np.diff(ps, axis=0), axis=1) / np.diff(ts)))


# The tracked arm overshoots the planned (kinematic) TCP speed: with a 2% margin the measured peak
# was 0.53-0.55 m/s for a 0.5 m/s plan (A4.md, What changed during implementation). Plan for 80% of the limit.
SPEED_MARGIN = 0.8


def plan_segment(ik: ArmIK, q0, q1, v_limit: float, grip0: float, grip1: float,
                 t_min: float = 0.5) -> Segment:
    """Shortest duration >= t_min with planned peak TCP speed <= SPEED_MARGIN * v_limit."""
    q0, q1 = np.asarray(q0, float), np.asarray(q1, float)
    v1 = peak_tcp_speed(ik, q0, q1, 1.0)     # speed scales as 1/duration
    T = max(t_min, v1 / (SPEED_MARGIN * v_limit))
    return Segment(q0, q1, grip0, grip1, T, v_limit)
