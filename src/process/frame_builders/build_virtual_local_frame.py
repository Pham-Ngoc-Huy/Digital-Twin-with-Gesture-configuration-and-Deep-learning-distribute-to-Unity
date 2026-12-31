from typing import Dict

import numpy as np

from src.utils import CfgParse, CrossProduct, Normalize

from ..base import Kinematics


class VirtualLocalFrame(Kinematics):
    """
    with `virtual-local-frame`:
    Landmark IDs:
        0: Wrist
        1, 2, 3, 4: Thumb CMC, MCP, IP, TIP
        5, 6, 7, 8: Index MCP, PIP, DIP, TIP
        9, 10, 11, 12: Middle MCP, PIP, DIP, TIP
        13, 14, 15, 16: Ring MCP, PIP, DIP, TIP
        17, 18, 19, 20: Pinky MCP, PIP, DIP, TIP

    """

    def __init__(self, hands_cfg_path: str | None = None):
        super().__init__(hands_cfg_path=hands_cfg_path)
        self.hands_cfg = CfgParse(path=self.hands_cfg_path).process()

        self.idx_wrist = self.hands_cfg["handmotion"]["wrist"]["wrist"]["index"]

        self.finger_indices: Dict[str, Dict[str, int]] = {}

        for finger_name in self.hands_cfg["fingers_name"]:
            finger_cfg = self.hands_cfg["handmotion"][finger_name]
            self.finger_indices[finger_name] = {
                joint_name: joint_info["index"]
                for joint_name, joint_info in finger_cfg.items()
            }

        self.finger_joint_order = {
            "thumb": ["cmc", "mcp", "ip", "tip"],
            "default": ["mcp", "pip", "dip", "tip"],
        }

        self.finger_segment_order = {
            "thumb": ["metacarpal", "proximal", "distal"],
            "default": ["proximal", "intermediate", "distal"],
        }

    def _get_points(self, root_points: np.ndarray) -> np.ndarray:
        points = np.asarray(root_points, dtype=np.float64)

        if points.shape != (21, 3):
            raise ValueError(f"Expected landmarks shape (21, 3), got {points.shape}")

        if not np.isfinite(points).all():
            raise ValueError("Landmarks contain NaN or Inf values")

        return points

    def _get_finger_points(
        self, points: np.ndarray, indices: Dict[str, int]
    ) -> Dict[str, np.ndarray]:
        return {joint_name: points[idx] for joint_name, idx in indices.items()}

    def _root_transformation(
        self, world_points: np.ndarray, root_state: Dict[str, np.ndarray]
    ) -> np.ndarray:
        if root_state is None:
            raise ValueError("Root state is missing.")

        if "origin" not in root_state or "rotation_matrix" not in root_state:
            raise ValueError("Invalid root state.")

        root_rotation_matrix = root_state["rotation_matrix"]
        root_origin = root_state["origin"]

        # this helps change from vector to new coordinates frame
        root_points = (world_points - root_origin) @ root_rotation_matrix

        return root_points

    def _compute_finger_geometry(
        self,
        finger_points: Dict[str, np.ndarray],
        joint_keys: list[str],
        segment_keys: list[str],
    ) -> Dict:
        geometry = {}

        for i, segment_name in enumerate(segment_keys):
            p_start = finger_points[joint_keys[i]]
            p_end = finger_points[joint_keys[i + 1]]

            vec = p_end - p_start

            geometry[segment_name] = {
                "vector": vec,
                "is_valid": bool(np.linalg.norm(vec) > 1e-8),
            }

        return geometry

    def _compute_base_segment_frame(
        self,
        segment_vector: Dict[str, Dict[str, np.ndarray]],
        seg1_name: str,
        seg2_name: str,
    ) -> Dict:
        vector_a = segment_vector[seg1_name]["vector"]
        vector_b = segment_vector[seg2_name]["vector"]

        if not (
            segment_vector[seg1_name]["is_valid"]
            and segment_vector[seg2_name]["is_valid"]
        ):
            return {"rotation_matrix": None, "is_valid": False}

        unit_a = Normalize(v=vector_a).process()
        unit_b = Normalize(v=vector_b).process()
        normal_vector = np.asarray(
            CrossProduct(v1=unit_a, v2=unit_b).process(), dtype=np.float64
        ).reshape(-1)

        # Scale-invariant collinearity guard: ||unit_a x unit_b|| = |sin(theta)|.
        # Avoids normalizing a tiny noise-dominated cross product on nearly straight fingers.
        collinear_sin_threshold = 0.2
        normal_magnitude = np.linalg.norm(normal_vector)
        x_ref = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        z_axis = unit_a

        if normal_magnitude < collinear_sin_threshold:
            # Straight/nearly collinear finger fallback: project root lateral axis onto plane normal to z_axis
            x_proj = x_ref - np.dot(x_ref, z_axis) * z_axis
            if np.linalg.norm(x_proj) < 1e-8:
                return {"rotation_matrix": None, "is_valid": False}
            x_axis = Normalize(v=x_proj).process()
        else:
            if np.dot(normal_vector, x_ref) < 0:
                normal_vector = (-1) * normal_vector
            x_axis = Normalize(v=normal_vector).process()

        y_axis = Normalize(v=CrossProduct(v1=z_axis, v2=x_axis).process()).process()

        rotation_matrix = np.column_stack([x_axis, y_axis, z_axis])
        return {
            "rotation_matrix": rotation_matrix,
            "x_axis": x_axis,
            "y_axis": y_axis,
            "z_axis": z_axis,
            "is_valid": True,
        }

    def _compute_subsequent_frame(
        self,
        base_frame: Dict,
        segment_vector: Dict[str, Dict[str, np.ndarray]],
        segment_name: str,
    ) -> Dict:
        if not base_frame["is_valid"]:
            return {"rotation_matrix": None, "is_valid": False}

        segment = segment_vector[segment_name]
        if not segment["is_valid"]:
            return {"rotation_matrix": None, "is_valid": False}

        inherited_x = base_frame["x_axis"]

        z_axis = Normalize(v=segment["vector"]).process()

        x_projected = inherited_x - np.dot(inherited_x, z_axis) * z_axis
        x_magnitude = np.linalg.norm(x_projected)

        if x_magnitude < 1e-8:
            return {"rotation_matrix": None, "is_valid": False}

        x_axis = x_projected / x_magnitude
        y_axis = Normalize(v=CrossProduct(v1=z_axis, v2=x_axis).process()).process()

        rotation_matrix = np.column_stack([x_axis, y_axis, z_axis])
        return {
            "rotation_matrix": rotation_matrix,
            "x_axis": x_axis,
            "y_axis": y_axis,
            "z_axis": z_axis,
            "is_valid": True,
        }

    def process(self, world_points: np.ndarray, root_state: Dict) -> Dict:
        world_points = self._get_points(root_points=world_points)

        root_points = self._root_transformation(
            world_points=world_points, root_state=root_state
        )

        result = {"wrist": root_points[self.idx_wrist]}

        for finger_name, indices in self.finger_indices.items():
            key_type = "thumb" if finger_name == "thumb" else "default"
            joint_keys = self.finger_joint_order[key_type]
            segment_keys = self.finger_segment_order[key_type]

            finger_points = self._get_finger_points(points=root_points, indices=indices)

            segment_vector = self._compute_finger_geometry(
                finger_points=finger_points,
                joint_keys=joint_keys,
                segment_keys=segment_keys,
            )

            seg1_frame = self._compute_base_segment_frame(
                segment_vector=segment_vector,
                seg1_name=segment_keys[0],
                seg2_name=segment_keys[1],
            )

            seg2_frame = self._compute_subsequent_frame(
                base_frame=seg1_frame,
                segment_vector=segment_vector,
                segment_name=segment_keys[1],
            )

            seg3_frame = self._compute_subsequent_frame(
                base_frame=seg1_frame,
                segment_vector=segment_vector,
                segment_name=segment_keys[2],
            )

            result[finger_name] = {
                "points": finger_points,
                "geometry": segment_vector,
                "local_frames": {
                    segment_keys[0]: seg1_frame,
                    segment_keys[1]: seg2_frame,
                    segment_keys[2]: seg3_frame,
                },
            }

        return result
