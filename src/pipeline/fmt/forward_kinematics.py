from tabulate import tabulate


def print_fk_validation(fk_report, recovery_report=None, precision=3):
    print("\n=== Forward-Kinematics-Validation (Cerveri Eq. 5) ===")
    if fk_report is None:
        print("Status: Waiting for Anthropometric Calibration")
        return

    headers = [
        "Finger",
        "Occlusion Recovery",
        "PIP Err (mm)",
        "DIP Err (mm)",
        "TIP Err (mm)",
        "RMSE (mm)",
    ]
    rows = []

    for finger, data in fk_report.items():
        rec_info = (recovery_report or {}).get(finger) or {}
        rec_list = rec_info.get("recovered") or []
        rec_str = ", ".join(rec_list) if rec_list else "None"

        if not data or not data.get("errors_mm"):
            rows.append([finger.upper(), rec_str, "-", "-", "-", "-"])
            continue

        errs = data["errors_mm"]
        pip_err = errs.get("pip")
        dip_err = errs.get("dip")
        tip_err = errs.get("tip")
        rmse_err = errs.get("rmse")

        rows.append(
            [
                finger.upper(),
                rec_str,
                f"{pip_err:.{precision}f}" if pip_err is not None else "-",
                f"{dip_err:.{precision}f}" if dip_err is not None else "-",
                f"{tip_err:.{precision}f}" if tip_err is not None else "-",
                f"{rmse_err:.{precision}f}" if rmse_err is not None else "-",
            ]
        )

    print(tabulate(rows, headers=headers, tablefmt="pretty"))
