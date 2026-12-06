from tabulate import tabulate


def print_calibrate_anthropometric_tabulate(anthropometric_output, precision=4):
    print("\n=== Calibration-Anthropometric-Model ===\n")

    if anthropometric_output is None:
        print("Status: Collecting Frames for Anthropometric Calibration")
        return

    if anthropometric_output["is_calibrated"] == "failed":
        print(
            f"Status: {anthropometric_output['is_calibrated']} \n"
            f"Reason: {anthropometric_output['reason']}"
        )
        return

    # if anthropometric_output.get
    headers = ["Finger", "Phalanx", "Calibration Status", "Length (m)"]

    rows = []

    for finger, frames in anthropometric_output.get(
        "anthropometric_parameters"
    ).items():
        for i, (frame, val) in enumerate(frames.items()):
            length = f"{val:>{precision + 4}.{precision}f}"
            rows.append(
                [
                    finger.upper() if i == 0 else "",
                    frame.lower(),
                    # anthropometric_output.get('is_calibrated'),
                    True,
                    length,
                ]
            )
    print(tabulate(rows, headers=headers, tablefmt="pretty"))
