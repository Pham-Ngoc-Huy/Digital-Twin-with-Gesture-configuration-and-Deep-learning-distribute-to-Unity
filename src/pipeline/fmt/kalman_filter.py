from tabulate import tabulate


def print_kalman_filter_stats(kalman_stats, precision=3):
    headers = [
        "Finger",
        "Joint",
        "theta (deg)",
        "omega (deg/s)",
        "R",
        "Q_theta",
        "Q_omega",
        "d_k (innov)",
        "eps_k (resid)",
    ]

    print("\n=== AEKF-Adaptive-Q-R ===\n")

    if not kalman_stats:
        print("Status: AEKF disabled or uninitialized")
        return

    rows = []
    for finger, joints in (kalman_stats or {}).items():
        first_finger_row = True

        if not joints:
            continue

        for joint_key, vals in joints.items():
            rows.append(
                [
                    finger.upper() if first_finger_row else "",
                    joint_key,
                    f"{vals['theta']:.{precision}f}",
                    f"{vals['omega']:.{precision}f}",
                    f"{vals['R']:.{precision}f}",
                    f"{vals['Q_theta']:.{precision}f}",
                    f"{vals['Q_omega']:.{precision}f}",
                    f"{vals['d']:.{precision}f}",
                    f"{vals['eps']:.{precision}f}",
                ]
            )
            first_finger_row = False

    if not rows:
        print("Status: no initialized joints yet")
        return

    print(tabulate(rows, headers=headers, tablefmt="pretty"))
