# Calibration & 3D Hand Model Fixes (2027-01-01)

Tổng hợp ngắn gọn các điểm đã sửa (ở đâu — sửa gì — tại sao) cho luồng calibration, hiệu năng pipeline và model 3D Unity.

---

## 1. Tách resting offset cho 4 ngón dài & mở rộng `calibrateOpenPoseNow`

- **File**: `3D_hand_visualizer/Assets/Scripts/RobotHandUDPController.cs`
- **Sửa gì**:
  - Tách `fingerRestingOffsetDeg` thành 3 biến riêng: `fingerMcpRestingOffsetDeg` (`15°`), `fingerPipRestingOffsetDeg` (`0°`), `fingerDipRestingOffsetDeg` (`0°`).
  - Bổ sung `CalibrateOpenPoseOffsets(...)` để khi tick `calibrateOpenPoseNow` trong Play Mode, script tự đo trung bình `mcp_fe`, `pip_fe`, `dip_fe` của 4 ngón dài cùng với các offset của ngón cái.
- **Tại sao**:
  - `joint_thickness` trong `cfg.yaml` giảm dần từ MCP (`17.08 mm`) $\rightarrow$ PIP (`7.31 mm`) $\rightarrow$ DIP (`4.95 mm`) $\rightarrow$ TIP (`0 mm`), tạo góc lệch tĩnh lớn ở MCP nhưng rất nhỏ ở PIP/DIP. Trừ chung `15°` làm các cử động gập nhỏ ở PIP/DIP bị kẹp về `0°` và bị Unity bỏ qua.

---

## 2. Đồng bộ `thumb_pronation_deg` từ `cfg.yaml` sang Unity

- **Files**:
  - `src/utils/udp_sender.py`
  - `test/test_udp_sender.py`
  - `3D_hand_visualizer/Assets/Scripts/RobotHandUDPController.cs`
- **Sửa gì**:
  - `HandUDPSender` đọc `angles_computation.thumb_pronation_deg` từ `cfg.yaml` và gửi thêm trường `"pronation_deg"` trong `payload["fingers"]["thumb"]` (cập nhật test tương ứng trong `test_udp_sender.py`).
  - `RobotHandUDPController` nhận `thumb.pronation_deg` và áp vào trục `X` của `Thumb_CMC` qua `thumbPronationSign` (cả chế độ UDP live lẫn `ApplyTestSweepTargets()`).
- **Tại sao**:
  - Trước đó `thumb_pronation_deg` (`45°`) chỉ dùng nội bộ bên Python để tính góc, còn bên Unity để trục `X` của `Thumb_CMC` bằng `0°`, khiến ngón cái gập ngang đâm thẳng vào ngón trỏ thay vì xoay sấp nhẹ ra trước rồi gập.

---

## 3. Chống xuyên mesh ngón cái khi nắm đấm

- **File**: `3D_hand_visualizer/Assets/Scripts/RobotHandUDPController.cs`
- **Sửa gì**:
  - Thêm `preventThumbMeshClipping` (`true`) và `minThumbFistOppositionDeg` (`52°`).
  - Khi cả `Index` và `Thumb` cùng gập (tư thế nắm đấm), tự động giữ `cmcFe` tối thiểu theo mức gập để `Thumb_CMC` đưa ra trước lòng bàn tay; cập nhật góc tương ứng trong `ApplyTestSweepTargets()`.
- **Tại sao**:
  - Rig Unity không dùng physics collision giữa các ngón; khi `cmc_fe` sau trừ offset còn nhỏ trong lúc nắm tay, `Thumb_MCP`/`Thumb_IP` gập xuyên qua mesh `Index`/`Middle`.

---

## 4. Chỉnh tỷ lệ các đốt ngón dài trên model 3D `.glb`

- **File**: `3D_hand_visualizer/Assets/Models/robot-hand-rigged.glb`
- **Sửa gì**:
  - Điều chỉnh vị trí `PIP`/`DIP` và scale dọc trục xương cho `Proximal` / `Middle` của `Index`, `Middle`, `Ring`, `Pinky` theo tỷ lệ `62% : 38%` trên tổng `Proximal + Middle` (giữ nguyên tổng chiều dài ngón, tiết diện, material và tên 35 nodes / 17 meshes).
- **Tại sao**:
  - Model gốc có đốt `Proximal` quá ngắn (`0.06–0.08`) và đốt `Middle` quá dài (`0.19–0.36`), làm khớp `PIP` nằm sát gốc `MCP` và đoạn giữa ngón trông thẳng tuốt khi gập.

---

## 5. Xóa `RobotHandUDPController` bị trùng trong Scene Unity

- **File**: `3D_hand_visualizer/Assets/Scenes/SampleScene.unity`
- **Sửa gì**:
  - Xóa component `RobotHandUDPController` thứ hai (`&1406444041` gắn trên `Hand_Rigged` / `1406444039` đang bật `testSweepMode: 1`), chỉ giữ lại `&1052737059` trên `Wrist_Flexion`.
- **Tại sao**:
  - Hai component cùng chạy `Slerp` lên chung 17 khớp mỗi frame, kéo ngược nhau 50/50 khiến ngón tay chỉ đi được ~1/2 trajectory và bị giật/khựng.

---

## 6. Bật/tắt `HandVisualizer3D` qua `cfg.yaml` & bỏ print mỗi frame

- **Files**:
  - `src/process/config/cfg.yaml`
  - `src/visualizer/hand_3d_plotter.py`
  - `src/pipeline/pipeline.py`
- **Sửa gì**:
  - Thêm block `visualizer_3d` (`enabled: false`, `update_every_n_frames: 2`) vào `cfg.yaml` và kiểm tra `self.enabled` trong `HandVisualizer3D` để bỏ qua tạo/vẽ cửa sổ Matplotlib 3D khi tắt.
  - Comment các `print(...)` và `self._log(result, states)` theo từng frame trong `PipeLine.run()`.
- **Tại sao**:
  - Render Matplotlib 3D qua Tk/X11 chặn luồng chính tới ~1 giây (kéo trễ cả UDP).
  - Sau khi calibration thành công, việc in thêm `print_fk_validation` và `print_calibrate_anthropometric_tabulate` (cộng 5 bảng trước đó) ở mọi frame làm nghẽn stdout và kéo tụt FPS của `Hand Tracking`.
