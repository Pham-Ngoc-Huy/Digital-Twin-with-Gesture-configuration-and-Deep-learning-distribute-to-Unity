from abc import ABC


class Visualizer(ABC):
    def __init__(self, hands_cfg_path: str):
        self.hands_cfg_path = hands_cfg_path

    def update(self):
        pass
