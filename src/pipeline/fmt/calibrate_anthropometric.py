from tabulate import tabulate


def print_calibrate_anthropometric_tabulate(anthropometric_output, precision=4):
    headers = ["Finger", "Phalanx", "Calibrated status", "Length"]

    rows = []

    print("\n=== Calibration-Anthropometric-Model ===")
    for finger, joints in anthropometric_output.items():
        for i, (joint, vals) in enumerate(joints.items()):
            orig = ", ".join(
                f"{x:>{precision + 4}.{precision}f}" for x in vals["origin"]
            )
            off = ", ".join(
                f"{x:>{precision + 4}.{precision}f}" for x in vals["offset_vector"]
            )

            rows.append(
                [
                    finger.upper() if i == 0 else "",
                    joint,
                    vals["is_valid"],
                    vals["sign"],
                    f"[{orig}]",
                    f"[{off}]",
                ]
            )
    print(tabulate(rows, headers=headers, tablefmt="pretty"))
