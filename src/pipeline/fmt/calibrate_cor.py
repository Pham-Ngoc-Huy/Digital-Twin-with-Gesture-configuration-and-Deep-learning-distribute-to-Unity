from tabulate import tabulate


def print_calibrate_cor_tabulate(cor_dict, precision=4):
    headers = [
        "Finger",
        "Phalanx",
        "Valid",
        "Sign",
        "Origin (x, y, z)",
        "Offset Vector (x, y, z)",
    ]
    rows = []

    print("\n=== Calibration-Center-Of-Rotation ===")
    for finger, joints in cor_dict.items():
        for i, (joint, vals) in enumerate(joints.items()):
            is_valid = bool(vals.get("is_valid", False))

            if vals.get("is_valid") and vals.get("origin") is not None:
                orig = ", ".join(
                    f"{x:>{precision + 4}.{precision}f}" for x in vals["origin"]
                )
                off = ", ".join(
                    f"{x:>{precision + 4}.{precision}f}" for x in vals["offset_vector"]
                )

                sign_val = vals["sign"]
                origin_val = orig
                offset_val = off

            else:
                sign_val = "-"
                origin_val = "-"
                offset_val = "-"

            rows.append(
                [
                    finger.upper() if i == 0 else "",
                    joint,
                    is_valid,
                    sign_val,
                    origin_val,
                    offset_val,
                ]
            )

    print(tabulate(rows, headers=headers, tablefmt="pretty"))
