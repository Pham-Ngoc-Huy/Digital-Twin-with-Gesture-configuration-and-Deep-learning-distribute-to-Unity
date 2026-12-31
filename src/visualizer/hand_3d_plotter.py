import matplotlib.pyplot as plt
import numpy as np

from src.utils import CfgParse

from .base import Visualizer


class HandVisualizer3D(Visualizer):
    """
    Trực quan hóa 3D thời gian thực (Non-blocking) trong hệ tọa độ Root:
    - Nét liền (Xanh): Khung xương từ tâm xoay CoR & điểm đã qua OcclusionRecovery.
    - Nét đứt (Cam): Khung xương tái tạo từ Forward Kinematics (chỉ dùng Góc + Chiều dài xương).
    """

    def __init__(self, hands_cfg_path: str, update_every_n_frames: int = 2):
        super().__init__(hands_cfg_path=hands_cfg_path)
        self.hands_cfg = CfgParse(path=self.hands_cfg_path).process()

        vis_cfg = self.hands_cfg.get("visualizer_3d") or {}
        self.enabled = bool(vis_cfg.get("enabled", True))
        self.fingers_name = self.hands_cfg.get(
            "fingers_name", ["index", "middle", "ring", "pinky"]
        )

        self.update_every_n_frames = max(
            1, int(vis_cfg.get("update_every_n_frames", update_every_n_frames))
        )
        self._frame_counter = 0
        self.fig = None

        if not self.enabled:
            return

        plt.ion()
        self.fig = plt.figure(figsize=(7, 7))
        self.fig.canvas.manager.set_window_title(
            "3D Hand Kinematics & FK Reconstruction"
        )
        self.ax = self.fig.add_subplot(111, projection="3d")

        # create Line3D for fast update not `ax.clear()`
        self.meas_lines = {}
        self.fk_lines = {}

        for idx, finger in enumerate(self.fingers_name):
            # Đường đo đạc / đã khôi phục (nét liền, chấm tròn)
            (line_m,) = self.ax.plot(
                xs=[],
                ys=[],
                zs=[],
                marker="o",
                markersize=5,
                linewidth=2.2,
                color="#1f77b4",
                label="Measured / Recovered (CoR)" if idx == 0 else "",
            )
            # Đường tái tạo Forward Kinematics (nét đứt, dấu X)
            (line_f,) = self.ax.plot(
                xs=[],
                ys=[],
                zs=[],
                marker="x",
                markersize=6,
                linewidth=1.8,
                linestyle="--",
                color="#ff7f0e",
                label="FK Reconstructed (Angles + Length)" if idx == 0 else "",
            )
            self.meas_lines[finger] = line_m
            self.fk_lines[finger] = line_f

        # Đường nối lòng bàn tay (Wrist -> Index MCP -> Middle MCP -> Ring MCP -> Pinky MCP -> Wrist)
        (self.palm_line,) = self.ax.plot(
            [],
            [],
            [],
            marker="s",
            markersize=5,
            linewidth=1.5,
            color="#2ca02c",
            label="Palm Frame",
        )

        # Vẽ 3 trục tọa độ tại gốc hệ Root (0, 0, 0)
        axis_len = 0.025  # 2.5 cm

        self.ax.quiver(X=0, Y=0, Z=0, U=axis_len, V=0, W=0, color="r", linewidth=1.5)

        self.ax.quiver(X=0, Y=0, Z=0, U=0, V=axis_len, W=0, color="g", linewidth=1.5)

        self.ax.quiver(X=0, Y=0, Z=0, U=0, V=0, W=axis_len, color="b", linewidth=1.5)

        self.ax.text(x=axis_len, y=0, z=0, s="+X", color="r", fontsize=8)

        self.ax.text(x=0, y=axis_len, z=0, s="+Y", color="g", fontsize=8)

        self.ax.text(x=0, y=0, z=axis_len, s="+Z (Distal)", color="b", fontsize=8)

        # Cố định khung nhìn (đơn vị: mét) quanh bàn tay
        self.ax.set_xlim(left=[-0.08, 0.08])
        self.ax.set_ylim(bottom=[-0.08, 0.08])
        self.ax.set_zlim(bottom=[-0.02, 0.14])
        self.ax.set_xlabel(xlabel="X (m)")
        self.ax.set_ylabel(ylabel="Y (m)")
        self.ax.set_zlabel(zlabel="Z (m)")
        self.ax.legend(loc="upper right", fontsize=8)

        # Góc nhìn 3/4 dễ quan sát độ gập ngón tay
        self.ax.view_init(elev=25, azim=-55)
        self.fig.tight_layout()
        plt.show(block=False)

    def _get_joint_point(
        self,
        local_state: dict,
        cor_state: dict,
        finger: str,
        frame_key: str,
        pt_key: str,
    ):
        f_cor = ((cor_state or {}).get(finger) or {}).get(frame_key) or {}

        if f_cor.get("is_valid") and f_cor.get("origin") is not None:
            return np.asarray(f_cor["origin"], dtype=np.float64)

        f_pts = ((local_state or {}).get(finger) or {}).get("points") or {}

        if f_pts.get(pt_key) is not None:
            return np.asarray(f_pts[pt_key], dtype=np.float64)

        return None

    def update(self, state: dict | None):
        if not self.enabled or state is None:
            return

        self._frame_counter += 1

        if self._frame_counter % self.update_every_n_frames != 0:
            return

        local_state = state.get("local") or {}
        cor_state = state.get("calibration_cor") or {}
        fk_state = state.get("forward_kinematics") or {}

        # Lấy tọa độ Wrist thực tế trong hệ Root (gốc Root là centroid lòng bàn tay)
        wrist_raw = local_state.get("wrist")
        if isinstance(wrist_raw, dict):
            wrist_raw = (wrist_raw.get("points") or {}).get("wrist")
        wrist = (
            np.asarray(wrist_raw, dtype=np.float64)
            if wrist_raw is not None
            else np.zeros(3, dtype=np.float64)
        )
        mcp_chain = [wrist]

        for finger in self.fingers_name:
            if finger == "thumb":
                f1, f2, f3 = ("metacarpal", "proximal", "distal")
                j1, j2, j3 = ("cmc", "mcp", "ip")
            else:
                f1, f2, f3 = ("proximal", "intermediate", "distal")
                j1, j2, j3 = ("mcp", "pip", "dip")

            p1 = self._get_joint_point(
                local_state=local_state,
                cor_state=cor_state,
                finger=finger,
                frame_key=f1,
                pt_key=j1,
            )
            p2 = self._get_joint_point(
                local_state=local_state,
                cor_state=cor_state,
                finger=finger,
                frame_key=f2,
                pt_key=j2,
            )
            p3 = self._get_joint_point(local_state, cor_state, finger, f3, j3)
            tip = self._get_joint_point(local_state, cor_state, finger, f3, "tip")

            if all(p is not None for p in [p1, p2, p3, tip]):
                pts_m = np.vstack([wrist, p1, p2, p3, tip])
                self.meas_lines[finger].set_data_3d(
                    pts_m[:, 0], pts_m[:, 1], pts_m[:, 2]
                )
                if finger != "thumb":
                    mcp_chain.append(p1)
            else:
                self.meas_lines[finger].set_data_3d([], [], [])

            # Vẽ chuỗi FK nếu đã hiệu chuẩn xong
            f_fk = (fk_state.get(finger) or {}).get("points_fk")

            if f_fk and all(k in f_fk for k in [j1, j2, j3, "tip"]):
                pts_f = np.vstack([wrist, f_fk[j1], f_fk[j2], f_fk[j3], f_fk["tip"]])

                self.fk_lines[finger].set_data_3d(pts_f[:, 0], pts_f[:, 1], pts_f[:, 2])

            else:
                self.fk_lines[finger].set_data_3d([], [], [])

        if len(mcp_chain) > 1:
            mcp_chain.append(wrist)
            palm_pts = np.vstack(mcp_chain)
            self.palm_line.set_data_3d(palm_pts[:, 0], palm_pts[:, 1], palm_pts[:, 2])

        self.fig.canvas.draw_idle()
        self.fig.canvas.flush_events()

    def close(self):
        if self.fig is not None:
            plt.close(self.fig)
            self.fig = None
