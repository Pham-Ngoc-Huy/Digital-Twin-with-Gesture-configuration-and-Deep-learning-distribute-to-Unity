class KalmanFilter1D:
    def __init__(self, q: float = 1.0, r: float = 4.0):
        self.q = q
        self.r = r
        self.x = None
        self.p = r
        self.p_pred = None
        self.k = None

    def update(self, z: float | None) -> float | None:
        if self.x is None:
            if z is None:
                return None
            self.x = z
            return self.x

        # --- PREDICT ---
        self.p_pred = self.p + self.q

        # if this frame is being occlusion, return the predict angle
        if z is None:
            self.p = self.p_pred
            return self.x

        # --- UPDATE ---
        self.k = self.p_pred / (self.p_pred + self.r)
        self.x = self.x + self.k * (z - self.x)
        self.p = (1.0 - self.k) * self.p_pred
        return self.x


kf = KalmanFilter1D(q=1.0, r=4.0)

# Giả lập góc index_mcp_fe qua 6 frame (Frame 4 bị mất tay)
raw_angles = [30.0, 36.0, 38.0, 31.0, None, 32.0]

for i, z in enumerate(raw_angles):
    out = kf.update(z)
    print(
        f"Frame {i}: z={str(z):>4} | p_pred = {kf.p_pred} | K = {kf.k} ->  x={out:.2f}  |  p={kf.p:.2f}"
    )
