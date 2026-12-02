import numpy as np

from .utils_base import Utils


class EuclideanDistance(Utils):
    def __init__(self, point_a: np.ndarray, point_b: np.ndarray):
        self.point_a = point_a
        self.point_b = point_b

    def process(self) -> float:
        point_a = np.asarray(self.point_a, dtype=np.float64)
        point_b = np.asarray(self.point_b, dtype=np.float64)

        if point_a.shape != (3,) or point_b.shape != (3,):
            raise ValueError("Both points must have shape (3,)")

        if not np.all(np.isfinite(point_a)) or not np.all(np.isfinite(point_b)):
            raise ValueError("Points must contain finite values")

        distance = np.linalg.norm(point_a - point_b)

        return float(distance)
