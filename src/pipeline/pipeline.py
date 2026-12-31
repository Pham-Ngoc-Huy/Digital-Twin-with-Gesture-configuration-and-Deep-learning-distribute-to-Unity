import cv2

from src.camera import HandMarker

from .fmt import (
    print_angles_computation,
    print_calibrate_anthropometric_tabulate,
    print_calibrate_aor_tabulate,
    print_calibrate_cor_tabulate,
    print_fk_validation,
    print_hand_kinematics,
    print_kalman_filter_stats,
)
from .hand_processor import HandProcessor


class PipeLine:
    def __init__(self, num_hands: int, hands_cfg_path: str):
        self.num_hands = num_hands
        self.window_name = "Hand Tracking"
        self._last_ts = None

        self.hand_marker = HandMarker(
            model="handtasks",
            num_hands=num_hands,
            hands_cfg_path=hands_cfg_path,
        )

        self.hand_processors = [
            HandProcessor(hands_cfg_path=hands_cfg_path) for _ in range(num_hands)
        ]
        self.root_frames = [processor.root_frame for processor in self.hand_processors]
        self.local_frames = [
            processor.local_frame for processor in self.hand_processors
        ]

        self.calibration_anthropometric_data = []

        self.calibration_anthropometric_status = "collecting"

        self.next_calibration_anthropometric_attempt = self.hand_processors[
            0
        ].calibration.next_calibration_anthropometric_attempt

        self.max_calibration_anthropometric_frames = self.hand_processors[
            0
        ].calibration.max_calibration_anthropometric_attempt

        self.anthropometric_parameters = None
        self.is_palm_calibrated = None

        self.anthropometric_full_results = None

    def _extract_world_landmarks(self, result):
        if result is None:
            return []
        return result.hand_world_landmarks or []

    def _is_new_result(self) -> bool:
        ts = self.hand_marker.latest_timestamp_ms
        if ts is None or ts == self._last_ts:
            return False
        self._last_ts = ts
        return True

    def _collect_calibration_anthropometric_data(self, state):
        """
        this function helps to collect enough `frames`
        condition:
            if number_of_frame `collected` >= max calibration frames:
                break

            if status of calibrarion anthropometric != collecting:
                break

            else: continue to collect and append to calibration
        """
        if self.calibration_anthropometric_status != "collecting":
            return

        if state is None:
            return

        if state["calibration_cor"] is None:
            return

        if (
            len(self.calibration_anthropometric_data)
            >= self.max_calibration_anthropometric_frames
        ):
            return

        self.calibration_anthropometric_data.append(state)

    def _attempt_anthropometric_calibration(self):
        if self.calibration_anthropometric_status != "collecting":
            return

        collected_frames = len(self.calibration_anthropometric_data)

        if collected_frames < self.next_calibration_anthropometric_attempt:
            return

        calibration_anthropometric_result = self.hand_processors[
            0
        ].calibration.process_anthropometric(
            calibration_data=self.calibration_anthropometric_data
        )

        if calibration_anthropometric_result["is_calibrated"]:
            self.calibration_anthropometric_status = "success"

            self.anthropometric_parameters = calibration_anthropometric_result[
                "anthropometric_parameters"
            ]

            self.anthropometric_full_results = calibration_anthropometric_result

            if not self.is_palm_calibrated:
                for processor in self.hand_processors:
                    processor.geo_constraints.calibrated_palm(
                        calibration_data=self.calibration_anthropometric_data
                    )
                self.is_palm_calibrated = True

            return

        if (
            self.next_calibration_anthropometric_attempt
            >= self.max_calibration_anthropometric_frames
        ):
            self.calibration_anthropometric_status = "failed"
            print("Maximum calibration attempts reached.")

        else:
            self.next_calibration_anthropometric_attempt += 100
            print(
                f"Next calibration attempt: {self.next_calibration_anthropometric_attempt} frames"
            )

    def process_frame(self, result):
        hands = self._extract_world_landmarks(result)
        return [
            processor.process(
                world_landmarks=hands[i] if i < len(hands) else None,
                anthropometric_params=self.anthropometric_parameters,
            )
            for i, processor in enumerate(self.hand_processors)
        ]

    def run(self):
        cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)

        try:
            frame_number = 0

            for frame, result in self.hand_marker.stream():
                if frame is None:
                    continue

                if self._is_new_result():
                    # print("=" * 80)
                    # print(f"Frame-number: {frame_number}")

                    states = self.process_frame(result)
                    state = states[0]

                    self._collect_calibration_anthropometric_data(state=state)

                    self._attempt_anthropometric_calibration()

                    if (
                        state is not None
                        and self.calibration_anthropometric_status == "success"
                    ):
                        state["calibration_anthropometric"] = (
                            self.anthropometric_full_results
                        )

                    # print("-" * 80)
                    # self._log(result, states)

                cv2.imshow(self.window_name, frame)
                if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                    break
                frame_number += 1
        finally:
            cv2.destroyAllWindows()

    def _log(self, result, states):
        hands = self._extract_world_landmarks(result)
        if hands:
            wrist = hands[0][0]
            print(f"world wrist: {wrist}")

        if not states or states[0] is None:
            return

        state = states[0]
        origin = state["root"]["origin"]

        print(f"root origin: {origin}")
        print(f"local frames: {len(state['local'])} fingers")
        print_hand_kinematics(hand_dict=state["local"], precision=4)

        calibration_cor = state["calibration_cor"]
        if calibration_cor is None:
            print("calibration skipped: > fill in [cfg.yaml] calibration values")
        else:
            valid = sum(
                frame["is_valid"]
                for finger in calibration_cor.values()
                for frame in finger.values()
            )
            total = sum(len(finger) for finger in calibration_cor.values())

            print("-" * 80)

            print(f"[calibrated center-of-origins] {valid}/{total} joints valid")
            print_calibrate_cor_tabulate(cor_dict=calibration_cor, precision=4)

        calibration_aor = state["calibration_aor"]
        print_calibrate_aor_tabulate(aor_dict=calibration_aor, precision=4)

        angles_computation = state["angles_computation"]

        print_angles_computation(angles_computation=angles_computation, precision=4)

        aekf = self.hand_processors[0].angle_aekf
        print_kalman_filter_stats(
            kalman_stats=aekf.get_stats() if aekf.enabled else None,
            precision=3,
        )

        print_fk_validation(state["forward_kinematics"], state["occlusion_recovery"])
        print_calibrate_anthropometric_tabulate(
            anthropometric_output=state["calibration_anthropometric"], precision=4
        )

    def close(self):
        self.hand_marker.close()

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()
