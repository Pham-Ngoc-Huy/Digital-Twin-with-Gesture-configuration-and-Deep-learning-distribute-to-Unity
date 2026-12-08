import numpy as np

from utils import CfgParse, CrossProduct, Normalize

from ..base import Kinematics


class AnglesComputation(Kinematics):
    def __init__(self, hands_cfg_path: str):
        super().__init__(hands_cfg_path=hands_cfg_path)
        self.hands_cfg = CfgParse(path=self.hands_cfg_path).process()
        self.dimension = self.hands_cfg["dimension"]

        self.fe_joints_dimension = self.dimension["flexion_extension"]
        self.aa_joints_dimension = self.dimension["abduction_adduction"]

        self.fingers_name = self.hands_cfg["fingers_name"]
        self.frame_mapping = self.hands_cfg["frames_mapping"]

    def _compute_joint_angles(
        self,
        v_parent: np.ndarray,
        v_child: np.ndarray,
        axis_dir: np.ndarray,
        degrees: bool = True,
    ) -> float:
        a = Normalize(v=axis_dir).process()

        vp_proj = v_parent - np.dot(a=v_parent, b=a) * a

        vc_proj = v_child - np.dot(a=v_child, b=a) * a

        vp_norm = Normalize(v=vp_proj)

        vc_norm = Normalize(v=vc_proj)

        sin_theta = np.dot(a=CrossProduct(v1=vp_norm, v2=vc_norm), b=a)

        cos_theta = np.dot(a=vp_norm, b=vc_norm)

        angle = np.arctan2(sin_theta, cos_theta)

        return float(np.degrees(angle)) if degrees else float(angle)

    def process(
        self, root_origin: np.ndarray, hand_dict: dict, cor: dict, aor: dict
    ) -> dict:
        result = {}

        for finger_name in self.fingers_name:
            result[finger_name] = {}

            pts = [
                root_origin["origin"],
                cor[finger_name]["mcp"],
                cor[finger_name]["pip"],
                cor[finger_name]["dip"],
                hand_dict[finger_name]["point"]["tip"],
            ]

            for joint_idx, joint in enumerate(self.fe_joints_dimension, start=1):
                v_parent = pts[joint_idx] - pts[joint_idx - 1]
                v_child = pts[joint_idx + 1] - pts[joint_idx]

                joint_angles = {}

                joint_angles["flexion_extension"] = self._compute_joint_angles(
                    v_parent=v_parent,
                    v_child=v_child,
                    axis_dir=aor[finger_name][joint]["flexion_extension"]["direction"],
                )

                if joint in self.aa_joints_dimension:
                    joint_angles["abduction_adduction"] = self._compute_joint_angles(
                        v_parent=v_parent,
                        v_child=v_child,
                        axis_dir=aor[finger_name][joint]["abduction_adduction"][
                            "direction"
                        ],
                    )

                result[finger_name][joint] = joint_angles

        return result
