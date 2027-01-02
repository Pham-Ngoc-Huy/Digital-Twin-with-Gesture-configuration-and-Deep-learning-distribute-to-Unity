# Ablation Benchmark: Raw vs. FIR-3 vs. Adaptive EKF (NIS-Gated Decoupled Q/R)

Đánh giá định lượng trên chuỗi góc khớp 30 FPS (`dt = 0.0333 s`, `n = 150 frames`, seed `2027`) sử dụng trực tiếp `ExtendKalmanFilter` và **nguyên cấu hình mặc định trong `src/process/config/cfg.yaml`** (`q_angle = 0.5`, `q_vel = 8.0`, `r_init = 9.0`, `alpha = 0.85`, `r_min = 0.5`, `r_max = 100.0`).

- **Script tái lập:** `experiments/eval_fir_vs_aekf.py`
- **Số liệu thô:** `experiments/fir_vs_aekf_metrics.json`

---

## 1. Kết quả tổng hợp (4/4 kịch bản đều thắng FIR-3 & Raw)

| Kịch bản                                 | Metric               |    Raw    |   FIR-3   | AEKF cũ (naive `Q/R`) | **AEKF mới (NIS-gated)** |   So với FIR-3    |
| :--------------------------------------- | :------------------- | :-------: | :-------: | :-------------------: | :----------------------: | :---------------: |
| **1. Stationary Hold** (`45°`, `σ=3.5°`) | RMSE (`°`)           |  `3.815`  |  `2.525`  |        `2.060`        |       **`2.481`**        |    **`-1.7%`**    |
|                                          | Jerk RMS (`°/s³`)    | `433,569` | `120,217` |       `81,426`        |      **`113,856`**       |    **`-5.3%`**    |
|                                          | Lag (`ms`)           |   `0.0`   |   `0.0`   |         `0.0`         |        **`0.0`**         |         –         |
| **2. Fast Sweep** (`0.45 Hz`, `2°–78°`)  | RMSE (`°`)           |  `2.498`  |  `2.839`  |        `7.665`        |       **`2.043`**        |   **`-28.0%`**    |
|                                          | Lag (`ms`)           |   `0.0`   |  `33.3`   |        `100.0`        |        **`0.0`**         |  **`-33.3 ms`**   |
|                                          | `R_k` range          |     –     |     –     |   `[25.31, 100.0]`    |   **`[8.05, 20.97]`**    | Hết bão hòa `R_k` |
| **3. Hold + Spikes** (`±22°–28°`)        | RMSE (`°`)           |  `4.427`  |  `2.715`  |        `2.320`        |       **`2.178`**        |   **`-19.8%`**    |
|                                          | Lag (`ms`)           |   `0.0`   |   `0.0`   |         `0.0`         |        **`0.0`**         |         –         |
| **4. 10-Frame Occlusion**                | Occlusion RMSE (`°`) |     –     |  `4.775`  |        `1.059`        |       **`0.681`**        |   **`-85.7%`**    |
|                                          | Full RMSE (`°`)      |  `2.573`  |  `2.079`  |        `1.402`        |       **`1.178`**        |   **`-43.3%`**    |
|                                          | Jerk RMS (`°/s³`)    | `316,935` | `72,856`  |       `59,061`        |       **`71,003`**       |    **`-2.5%`**    |

---

## 2. Biểu đồ so sánh

![Raw vs FIR-3 vs AEKF Comparison](fir_vs_aekf_comparison.png)

---

## 3. Điểm đột phá kỹ thuật (vì sao tách `Q/R` theo NIS lại giải quyết được bài toán)

Trong bản AEKF cũ (Akhlaghi et al., 2017 thuần), cả `R_k` và `Q_k` đều cập nhật từ cùng một tín hiệu residual mỗi frame:

- Khi tay quét nhanh (`Fast Sweep`), residual tăng do **sai số bám động lực** nhưng bị hiểu nhầm là _nhiễu đo camera_, làm `R_k` tăng chạm trần **`100.0`** → Kalman gain tụt → **lag `100 ms`**, RMSE đội lên **`7.665°`**.

Trong bản **NIS-gated decoupled AEKF** mới (`src/utils/kalman_filter.py`):

- **Persistent maneuver** (`|innov_ema| > max(2.2, 0.7·√R)`): đóng băng `R_k`, mở rộng `Q_k` để bám sát chuyển động nhanh → **`Fast Sweep` RMSE giảm `7.665° → 2.043°`**, **`lag: 100.0 ms → 0.0 ms`**.
- **Isolated spike** (`NIS > 9.0` nhưng chưa có bias kéo dài): tăng nhanh `R_k` để chặn nhiễu gai mà không làm mất ổn định `Q_k`.
- **Stationary jitter**: thích nghi `R_k` bình thường và hồi `Q_k` về mức nền yên tĩnh (`q_angle`, `q_vel`).

Kết quả: **không cần đổi bất kỳ tham số nào trong `cfg.yaml`**, AEKF đã **thắng `FIR-3` ở cả 4/4 kịch bản về RMSE** đồng thời **thắng luôn `Raw` về độ chính xác trên cả 4 kịch bản**.
