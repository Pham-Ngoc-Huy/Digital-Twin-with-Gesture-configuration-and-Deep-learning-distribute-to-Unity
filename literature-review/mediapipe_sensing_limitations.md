# Limitations of MediaPipe Hands Sensing

Tổng hợp các giới hạn chính thức được **Google Research** công bố cho **MediaPipe Hands** (_Zhang et al., 2020_ và _Google Model Card_), ánh xạ trực tiếp sang các hiện tượng quan sát được trong repository và hướng bù trừ kỹ thuật cho hệ thống Digital Twin phục hồi chức năng bàn tay.

---

## 1. Bảng ánh xạ giới hạn Sensing → Vấn đề thực tế trong Repo

| Nhóm giới hạn (Google Research)                            | Mô tả gốc                                                                                                                                            | Biểu hiện thực tế trong repo                                                                                                                | Giải pháp bù trừ trong hệ thống                                                                                                                                                   |
| :--------------------------------------------------------- | :--------------------------------------------------------------------------------------------------------------------------------------------------- | :------------------------------------------------------------------------------------------------------------------------------------------ | :-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Single-camera depth ambiguity (`2.5D` pseudo-skeleton)** | Đầu vào chỉ là 1 camera RGB đơn (không có RGB-D/multi-view), nên độ sâu `z` chỉ là ước lượng tương đối.                                              | Góc `MCP` ở tư thế nắm đấm `T03-fist` bị nén còn `39.7°` (`index`) và `22.0°` (`pinky`); `T02-back-of-hand` FK RMSE cao (`10.98–21.03 mm`). | 2-point calibration (`Open Hand ↔ Closed Fist`), đặt camera nghiêng `30°–45°`, và hướng phát triển bù góc từ độ co ngắn 2D (_foreshortening ratio_).                             |
| **Self-occlusion (tự che khuất)**                          | Khi các ngón nắm chặt hoặc xếp chồng lên nhau theo góc nhìn camera, landmark bị trôi hoặc nhảy dấu.                                                  | Rung/giật khi nắm đấm (`T03`, `T04`, `T07`); `Thumb` trước khi thêm `thumb_pronation_deg = 45°` bị lật dấu `ip_fe` (`-162.6°`, `-93.1°`).   | `OcclusionRecovery`, `collinear_sin_threshold = 0.2` trong `VirtualLocalFrame`, `thumb_pronation_deg`, và dự đoán **predict-only** của AEKF khi `valid = False`.                  |
| **Non-uniform spatial error**                              | Sai số **nhỏ nhất ở lòng bàn tay / MCP**, **lớn nhất ở đầu ngón tay (fingertips)** do bậc tự do cao và mơ hồ che khuất.                              | Khớp xa (`PIP`, `DIP`, `tip`) dao động mạnh hơn vùng gốc bàn tay khi stream thời gian thực.                                                 | Ràng buộc sinh cơ học `θ_DIP = (2/3)·θ_PIP` (Cerveri et al., 2007) kết hợp dải RoM sinh lý và bộ lọc **NIS-gated AEKF**.                                                          |
| **Blur, low-light & sensor noise**                         | Nhòe chuyển động, thiếu sáng và nhiễu cảm biến webcam làm tăng sai số phát hiện landmark tức thời.                                                   | Xuất hiện spike góc đột ngột và jitter cao khi giữ tay yên hoặc quét nhanh.                                                                 | **NIS-gated decoupled AEKF** (`src/utils/kalman_filter.py`): tăng `R_k` khi gặp spike/nhiễu tĩnh, mở rộng `Q_k` khi chuyển động nhanh (`Fast Sweep` RMSE `2.043°`, lag `0.0 ms`). |
| **Dataset & domain shift**                                 | Huấn luyện kết hợp ảnh thực và dữ liệu tổng hợp (synthetic); độ nhạy có thể thay đổi theo nền, ánh sáng, màu da hoặc phụ kiện (găng tay, trang sức). | Sai lệch nền (`resting curvature` thay đổi theo khoảng cách camera và góc tay trái/phải).                                                   | Hiệu chuẩn tư thế mở tay (`calibrateOpenPoseNow`) và giới hạn vùng ứng dụng rõ ràng trong báo cáo.                                                                                |

---

## 2. Giới hạn về phạm vi ứng dụng (Out-of-Scope Applications)

Theo **Google Model Card**, MediaPipe Hands **không** được thiết kế cho:

1. **Tay bị che phủ nặng:** đeo găng tay dày, cầm vật che khuất bàn tay, hoặc trang sức/hình xăm che mất đặc trưng cấu trúc da.
2. **Đám đông / nhiều bàn tay chồng lấp:** tách và theo dõi đồng thời khi các tay giao nhau dày đặc.
3. **Quyết định y tế quan trọng (High-stakes medical decisions):** không phải thiết bị y tế chẩn đoán hay thay thế bác sĩ.
   - _Định vị cho luận văn:_ Hệ thống trong repo được xác định là **công cụ hỗ trợ luyện tập biofeedback & ghi nhận chỉ số định lượng tham khảo (assistive research prototype)**, không dùng để tự động chẩn đoán hoặc kê phác đồ điều trị.
4. **Nhận dạng sinh trắc học / giám sát danh tính.**

---

## 3. Lưu ý giải phẫu riêng của MediaPipe Hand Landmarker

- **Không có landmark cẳng tay:** Chuỗi 21 điểm bắt đầu từ `Wrist` (landmark `0`), nên không thể đo trực tiếp góc gập/nghiêng cổ tay giải phẫu (`Wrist Flexion/Deviation`) so với cẳng tay từ một mô hình bàn tay đơn lẻ.

---

## 4. Tài liệu tham khảo (References)

1. **Zhang, F., Bazarevsky, V., Vakunov, A., Tkachenka, A., Sung, G., Chang, C.-L., & Grundmann, M. (2020).** _MediaPipe Hands: On-device Real-time Hand Tracking._ CVPR Workshop on Computer Vision for Augmented and Virtual Reality (Google Research).
2. **Google MediaPipe.** _Hand Landmarker Model Card._ Official Model Card documentation (limitations, spatial error distribution, and out-of-scope uses).
3. **Cerveri, P., De Momi, E., Lopomo, N., Baud-Bovy, G., Barros, R. M. L., & Ferrigno, G. (2007).** _Finger kinematic modeling and real-time hand motion estimation._ Annals of Biomedical Engineering, 35(11), 1989–2002.
