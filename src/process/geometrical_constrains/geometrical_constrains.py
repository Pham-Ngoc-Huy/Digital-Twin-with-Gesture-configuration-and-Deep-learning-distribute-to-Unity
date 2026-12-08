from ..base import Kinematics


class GeometricalConstraints(Kinematics):
    def __init__(self, hands_cfg_path: str):
        super().__init__(hands_cfg_path=hands_cfg_path)
