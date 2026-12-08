from tabulate import tabulate


def print_calibrate_aor_tabulate(aor_dict, precision=4):
    headers = [
        "Finger",
        "Joint",
        "Degree Of Freedom (DOF)",
        "Valid",
        "Origin (x, y, z)",
        "Direction (x, y, z)",
        "Lambdas",
        "Axis Points [Lambda] (3x3)",
    ]
    rows = []

    print("\n=== Calibration-Axis-Of-Rotation ===")

    for finger, joints in aor_dict.items():
        first_finger_row = True

        for joint, dofs in joints.items():
            for dof_idx, (dof_name, vals) in enumerate(dofs.items()):
                is_valid = vals.get("is_valid", False)

                if is_valid:
                    orig = ", ".join(
                        f"{x:>{precision + 4}.{precision}f}" for x in vals["origin"]
                    )
                    direction = ", ".join(
                        f"{x:>{precision + 4}.{precision}f}" for x in vals["direction"]
                    )
                    lambdas = ", ".join(f"{x:g}" for x in vals["lambda_values"])

                    # Format 3x3 axis_points across 3 lines inside the same cell
                    pts_lines = [
                        f"[{', '.join(f'{x:>{precision + 4}.{precision}f}' for x in pt)}]"
                        for pt in vals["axis_points"]
                    ]
                    axis_pts_str = "\n".join(pts_lines)
                    orig_str = f"[{orig}]"
                    dir_str = f"[{direction}]"
                    lam_str = f"[{lambdas}]"

                else:
                    orig_str = "-"
                    dir_str = "-"
                    lam_str = "-"
                    axis_pts_str = "-"

                rows.append(
                    [
                        finger.upper() if first_finger_row else "",
                        joint.upper() if dof_idx == 0 else "",
                        dof_name,
                        is_valid,
                        orig_str,
                        dir_str,
                        lam_str,
                        axis_pts_str,
                    ]
                )
                first_finger_row = False

    print(tabulate(rows, headers=headers, tablefmt="pretty"))
