from tabulate import tabulate


def fmt_vec(vec, precision=4):
    if vec is None:
        return "None"
    vals = ", ".join(f"{x:>{precision + 4}.{precision}f}" for x in vec)
    return f"[{vals}]"


def print_hand_kinematics(hand_dict, precision=4):
    # 1. Points & Geometry Vectors
    geom_headers = [
        "Finger",
        "Joint / Segment",
        "Point (x, y, z)",
        "Segment Vector (x, y, z)",
        "Valid",
    ]
    geom_rows = []

    long_seg_map = [
        ("mcp", "proximal_vector"),
        ("pip", "intermediate_vector"),
        ("dip", "distal_vector"),
        ("tip", None),
    ]
    thumb_seg_map = [
        ("cmc", "metacarpal_vector"),
        ("mcp", "proximal_vector"),
        ("ip", "distal_vector"),
        ("tip", None),
    ]

    for finger, content in hand_dict.items():
        if finger == "wrist" or not isinstance(content, dict):
            continue

        pts = content.get("points") or {}
        geom = content.get("geometry") or {}
        seg_map = thumb_seg_map if finger == "thumb" else long_seg_map

        for i, (pt_key, vec_key) in enumerate(seg_map):
            vec_info = geom.get(vec_key) if vec_key else None
            vec_str = fmt_vec(vec_info.get("vector"), precision) if vec_info else "-"
            valid_str = str(bool(vec_info.get("is_valid"))) if vec_info else "-"

            geom_rows.append(
                [
                    finger.upper() if i == 0 else "",
                    pt_key.upper(),
                    fmt_vec(pts.get(pt_key), precision),
                    vec_str,
                    valid_str,
                ]
            )

    print("=== Points-and-Geometry-Vectors ===")
    print(tabulate(geom_rows, headers=geom_headers, tablefmt="pretty"))

    # 2. Local Coordinate Frames (X, Y, Z axes form the columns of rotation_matrix)
    frame_headers = [
        "Finger",
        "Phalanx",
        "Valid",
        "X Axis (x, y, z)",
        "Y Axis (x, y, z)",
        "Z Axis (x, y, z)",
    ]
    frame_rows = []

    for finger, content in hand_dict.items():
        if finger == "wrist" or not isinstance(content, dict):
            continue

        local_frames = content.get("local_frames") or {}
        for i, (phalanx, frame) in enumerate(local_frames.items()):
            frame_rows.append(
                [
                    finger.upper() if i == 0 else "",
                    phalanx,
                    bool(frame.get("is_valid")),
                    fmt_vec(frame.get("x_axis"), precision),
                    fmt_vec(frame.get("y_axis"), precision),
                    fmt_vec(frame.get("z_axis"), precision),
                ]
            )

    print("\n=== Local-Frames-(Axes) ===")
    print(tabulate(frame_rows, headers=frame_headers, tablefmt="pretty"))
