# T01–T08 Static Pose Evaluation (Post-CoR Fix)

Evaluation of the biomechanical pipeline (`HandProcessor` + `AnthropometricModel` calibrated on `T01-open-palm`) across all 8 static landmark samples in `src/data/landmarks/` after fixing `VirtualLocalFrame` (straight-finger fallback) and `CalibrationCenterOfRotation` (flexion-invariant offset sign).

## 1. Key Findings

- **CoR Stability (0°–180° Flexion):**
  - **0 / 12** long-finger CoR sign flips and **0** invalid frames across all 8 poses (`T01–T08`), down from up to 8/12 flips before the fix.
- **Improved Fist Kinematics & FK Accuracy:**
  - `T03-fist` `index` RMSE dropped **`16.06 mm → 6.37 mm`** (`middle`: `10.90 mm → 5.73 mm`); `index` angles recovered from `(110.0°, 0.0°)` to realistic **`PIP = 68.0°`, `DIP = 52.1°`**.
  - `T04-back-facing-fist` `index` RMSE dropped **`9.55 mm → 4.60 mm`** (`middle`: `15.83 → 9.42 mm`, `ring`: `12.27 → 6.75 mm`).
- **Remaining Bottlenecks:**
  - **Thumb under flexion/occlusion:** `thumb` RMSE stays high in `T03` (`27.76 mm`), `T04` (`39.94 mm`), `T05` (`28.70 mm`), and `T07` (`31.58 mm`), with `ip_fe` wrapping to `-162.6°` (`T03`) and `-93.1°` (`T04`) due to placeholder `[-180°, 180°]` RoM limits and no thumb occlusion recovery.
  - **Back-of-hand & extreme rotation (`T02`, `T06`):** Monocular MediaPipe depth ambiguity causes `16.1–37.5 mm` RMSE (`T02`) and negative raw `Index PIP/DIP` angles clamping to `0.0°` (`T06`).

---

## 2. Quantitative Summary (FK RMSE in mm)

| Sample                  | Thumb | Index | Middle | Ring  | Pinky | Long-Finger CoR Sign Flips |
| :---------------------- | :---: | :---: | :----: | :---: | :---: | :------------------------: |
| `T01-open-palm`         | 0.26  | 1.56  | 11.78  | 4.72  | 6.20  |           0 / 12           |
| `T02-back-of-hand`      | 21.03 | 16.81 | 34.77  | 37.47 | 30.20 |           0 / 12           |
| `T03-fist`              | 27.76 | 6.37  |  5.73  | 7.26  | 10.07 |           0 / 12           |
| `T04-back-facing-fist`  | 39.94 | 4.60  |  9.42  | 6.75  | 30.96 |           0 / 12           |
| `T05-partial-flexion`   | 28.70 | 15.63 |  7.24  | 1.64  | 7.24  |           0 / 12           |
| `T06-rotate-hand`       | 16.12 | 26.08 | 15.93  | 17.88 | 30.03 |           0 / 12           |
| `T07-rotate-hand-flex`  | 31.58 | 12.33 | 10.53  | 11.65 | 13.99 |           0 / 12           |
| `T08-individual-finger` | 4.06  | 24.78 |  7.07  | 6.64  | 6.08  |           0 / 12           |

---

## 3. Visualizations

### CoR Offset Sign & Validity Across `T01–T08`

> `THU-*` is `+1` (`joint_thickness = 0.0`). All 12 long-finger joints remain consistently `-1` (orange) across every pose.

![CoR Status Heatmap](cor_status_heatmap.png)

### Forward Kinematics RMSE (`mm`)

![FK RMSE Comparison](fk_rmse_comparison.png)

### Joint Angles (`Thumb` vs. `Index`)

![Joint Angles Summary](joint_angles_summary.png)

---

## 4. Next Steps

1. **Thumb RoM & Occlusion Recovery:** Replace `[-180°, 180°]` placeholder limits in `cfg.yaml` and extend `OcclusionRecovery` to the thumb.
2. **Live Camera + Unity UDP Check:** Verify real-time flexion stability with webcam input and UDP streaming.
