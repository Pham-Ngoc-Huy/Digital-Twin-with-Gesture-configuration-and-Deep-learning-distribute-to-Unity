from tabulate import tabulate


def print_angles_computation(angles_computation, precision=4):
    headers = [
        "Finger",
        "Joint",
        "Degree Of Freedom (DOF)",
        "Valid",
        "Angle (degree)",
    ]

    print("\n=== Angles-Computation ===\n")

    if angles_computation is None:
        print("Status: angles computation unavailable")
        return

    rows = []
    for finger, joints in (angles_computation or {}).items():
        first_finger_row = True

        if not joints:
            rows.append([finger.upper(), "-", "-", False, "-"])
            continue

        for joint, dofs in joints.items():
            if not dofs:
                rows.append(
                    [
                        finger.upper() if first_finger_row else "",
                        joint.upper(),
                        "-",
                        False,
                        "-",
                    ]
                )
                first_finger_row = False
                continue

            is_valid = bool(dofs.get("is_valid")) if isinstance(dofs, dict) else False
            dof_items = (
                [(k, v) for k, v in dofs.items() if k != "is_valid"]
                if isinstance(dofs, dict)
                else []
            )

            if not dof_items:
                rows.append(
                    [
                        finger.upper() if first_finger_row else "",
                        joint.upper(),
                        "-",
                        is_valid,
                        "-",
                    ]
                )
                first_finger_row = False
                continue

            for dof_idx, (dof_name, val) in enumerate(dof_items):
                angle = "-" if val is None else f"{float(val):.{precision}f}"
                rows.append(
                    [
                        finger.upper() if first_finger_row else "",
                        joint.upper() if dof_idx == 0 else "",
                        dof_name,
                        is_valid and val is not None,
                        angle,
                    ]
                )
                first_finger_row = False

    print(tabulate(rows, headers=headers, tablefmt="pretty"))
