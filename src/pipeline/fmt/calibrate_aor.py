from tabulate import tabulate


def print_calibrate_aor_tabulate(aor_dict, precision=4):
    headers = [
        "Finger",
        "Joint",
        "Valid",
        "Origin (x, y, z)",
        "Direction (x, y, z)",
        "Lambdas",
        "Axis Points [Lambda] (3x3)",
    ]
    rows = []

    print("\n=== Calibration-Axis-Of-Rotation ===")
    for finger, joints in aor_dict.items():
        for i, (joint, vals) in enumerate(joints.items()):
            orig = ", ".join(
                f"{x:>{precision + 4}.{precision}f}" for x in vals["origin"]
            )
            direction = ", ".join(
                f"{x:>{precision + 4}.{precision}f}" for x in vals["direction"]
            )
            lambdas = ", ".join(f"{x:g}" for x in vals["lambda_values"])

            # Format 3x3 axis_points across 3 lines inside the same cell
            pts_lines = []
            for pt in vals["axis_points"]:
                pt_str = ", ".join(f"{x:>{precision + 4}.{precision}f}" for x in pt)
                pts_lines.append(f"[{pt_str}]")
            axis_pts_str = "\n".join(pts_lines)

            rows.append(
                [
                    finger.upper() if i == 0 else "",
                    joint.upper(),
                    vals["is_valid"],
                    f"[{orig}]",
                    f"[{direction}]",
                    f"[{lambdas}]",
                    axis_pts_str,
                ]
            )

    print(tabulate(rows, headers=headers, tablefmt="pretty"))
