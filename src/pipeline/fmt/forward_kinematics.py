from tabulate import tabulate


def print_fk_validation(fk_report, recovery_report=None, precision=3):
    print("\n=== Forward-Kinematics-Validation (Cerveri Eq. 5) ===")
    if fk_report is None:
        print("Status: Waiting for Anthropometric Calibration")
        return

    headers = [
        "Finger",
        "Occlusion Recovery",
        "Joint 2 Err (PIP/MCP) (mm)",
        "Joint 3 Err (DIP/IP) (mm)",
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
        if finger == "thumb":
            j2_err = errs.get("mcp")
            j3_err = errs.get("ip")
        else:
            j2_err = errs.get("pip")
            j3_err = errs.get("dip")

        tip_err = errs.get("tip")
        rmse_err = errs.get("rmse")

        rows.append(
            [
                finger.upper(),
                rec_str,
                f"{j2_err:.{precision}f}" if j2_err is not None else "-",
                f"{j3_err:.{precision}f}" if j3_err is not None else "-",
                f"{tip_err:.{precision}f}" if tip_err is not None else "-",
                f"{rmse_err:.{precision}f}" if rmse_err is not None else "-",
            ]
        )

    print(tabulate(rows, headers=headers, tablefmt="pretty"))
