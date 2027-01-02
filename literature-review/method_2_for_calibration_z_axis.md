# Method 2: Physics-Informed Residual MLP for Z-Axis Deep-Flexion Compensation

Tài liệu ghi lại ý tưởng thiết kế mô-đun bù góc gập sâu (nén trục `Z` của MediaPipe) bằng **PyTorch Residual MLP** kết hợp ràng buộc sinh cơ học (Cerveri et al., 2007) và thông tin co ngắn hình chiếu 2D (_foreshortening ratio_).

---

## 1. Động lực & Vấn đề gốc

Trên bộ kiểm thử `T03-fist.npy` (tư thế nắm đấm gập sâu):

- Landmark thô MediaPipe bị nén độ sâu trục `Z`, khiến góc `MCP` chỉ đạt **`39.7°` (`index`)** và **`22.0°` (`pinky`)** thay vì `~75°–90°` ngoài đời.
- Hậu quả xảy ra ở **cả Matplotlib 3D visualizer lẫn Unity**: bàn tay 3D chỉ đi được khoảng nửa biên độ gập dù người dùng nắm chặt tay.
- **Nhận xét then chốt:** Khi ngón tay gập hướng về camera, trục `Z` kém chính xác nhưng **toạ độ ảnh 2D `(x, y)` vẫn rất ổn định**. Chiều dài chiếu 2D của mỗi đốt ngón tay rút ngắn theo quy luật lượng giác:

$$r_{2D} = \frac{\|p_{i+1}^{2D} - p_i^{2D}\|}{L_{\text{cal}}^{2D}} \approx \cos(\theta_{\text{flex}})$$

trong đó $L_{\text{cal}}^{2D}$ được lấy từ kết quả **`anthropometric calibration`** đã có sẵn trong repository.

---

## 2. Kiến trúc đề xuất (Residual Learning với PyTorch)

Thay vì học lại toàn bộ góc khớp từ đầu, mạng chỉ học **phần bù $\Delta\theta$** cộng vào đầu ra hiện tại của biomechanical engine:

$$\hat{\theta} = \theta_{\text{pipeline}} + \Delta\theta_{\text{MLP}}\big(\theta_{\text{pipeline}},\ r_{2D},\ R_{\text{root}}\big)$$

- **Input (~25–30 features):** góc hiện tại từ pipeline ($\theta_{\text{pipeline}}$), tỉ lệ co ngắn 2D từng đốt ($r_{2D}$), và hướng bàn tay ($R_{\text{root}}$).
- **Backbone tối giản (siêu nhẹ, `< 0.5 ms` suy luận):**
  - `Linear(in_dim, 64) → SiLU → Linear(64, 64) → SiLU → Linear(64, out_dof)`
- **Output:** vector phần bù góc $\Delta\theta$ cho từng bậc tự do.
- **Hiệu quả:** hội tụ nhanh hơn với tập dữ liệu nhỏ, ít overfit, và giữ nguyên tính diễn giải của mô hình sinh cơ học.

---

## 3. Loss Function (Physics-Informed / Biomechanically Constrained)

$$\mathcal{L} = \mathcal{L}_{\text{angle}} + \lambda_1 \mathcal{L}_{\text{coupling}} + \lambda_2 \mathcal{L}_{\text{RoM}} + \lambda_3 \mathcal{L}_{\text{FK}} + \lambda_4 \mathcal{L}_{\text{smooth}}$$

1. **$\mathcal{L}_{\text{angle}}$ — Sai số góc (Huber / Smooth L1):**
   So $\hat{\theta}$ với ground truth $\theta_{\text{GT}}$ (từ camera góc nghiêng hoặc cảm biến ngoài). Dùng _Smooth L1 / Huber_ để giảm ảnh hưởng của các frame MediaPipe outlier.
2. **$\mathcal{L}_{\text{coupling}}$ — Ràng buộc gân gấp liên khớp (Cerveri et al., 2007):**
   $$\mathcal{L}_{\text{coupling}} = \sum_{f \in \{\text{index, middle, ring, pinky}\}} \left(\hat{\theta}_{f,\text{DIP}} - \tfrac{2}{3}\hat{\theta}_{f,\text{PIP}}\right)^2$$
3. **$\mathcal{L}_{\text{RoM}}$ — Phạt mềm vượt biên độ sinh lý (`cfg.yaml`):**
   $$\mathcal{L}_{\text{RoM}} = \sum_j \Big(\max(0,\, \theta_{j,\min} - \hat{\theta}_j)^2 + \max(0,\, \hat{\theta}_j - \theta_{j,\max})^2\Big)$$
4. **$\mathcal{L}_{\text{FK}}$ — Nhất quán hình học Forward Kinematics (tuỳ chọn):**
   Chiếu $\hat{\theta}$ qua FK về mặt phẳng 2D và phạt sai lệch so với landmark 2D MediaPipe.
5. **$\mathcal{L}_{\text{smooth}}$ — Độ mượt theo thời gian (tuỳ chọn khi train theo chuỗi):**
   Phạt $(\hat{\theta}_t - \hat{\theta}_{t-1})^2$ hoặc jerk bậc 3 $(\Delta^3\hat{\theta}_t)^2$ để giảm rung ngay từ đầu ra.

---

## 4. Module chọn thiết bị GPU / CPU (Single Source of Truth)

Cấu hình `device: "auto"` trong `src/process/config/cfg.yaml` (hỗ trợ cả **Ubuntu/Docker NVIDIA CUDA** và **macOS Apple Silicon MPS**):

```python
def get_device(preferred: str = "auto") -> torch.device:
    if preferred != "auto":
        return torch.device(preferred)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")
```

> **Lưu ý thực nghiệm latency:**
>
> - **Training (batch lớn):** ưu tiên `cuda` hoặc `mps`.
> - **Live inference (`batch_size = 1`, MLP nhỏ 3 tầng):** `cpu` thường nhanh hơn GPU vì tránh chi phí truyền tensor CPU ↔ GPU (`~0.1–0.5 ms`). Cần benchmark cả 3 mode khi chốt cấu hình deploy.

---

## 5. Kế hoạch thực nghiệm Ablation cho Luận văn

| Phiên bản                | Mô tả                                                                                                                                                 | Metric đánh giá                                                      |
| :----------------------- | :---------------------------------------------------------------------------------------------------------------------------------------------------- | :------------------------------------------------------------------- |
| **Baseline**             | `θ_pipeline` (không MLP)                                                                                                                              | RMSE góc gập sâu (`MCP`), tỉ lệ vi phạm RoM/coupling, latency (`ms`) |
| **Data-only MLP**        | Chỉ dùng $\mathcal{L}_{\text{angle}}$                                                                                                                 | So sánh mức cải thiện RMSE trên `T03-fist` / video thực              |
| **Physics-Informed MLP** | Đầy đủ $\mathcal{L}_{\text{angle}} + \lambda_1\mathcal{L}_{\text{coupling}} + \lambda_2\mathcal{L}_{\text{RoM}} (+ \lambda_3\mathcal{L}_{\text{FK}})$ | Chứng minh giảm đồng thời RMSE gập sâu và vi phạm sinh cơ học        |

---

## 6. Tài liệu tham khảo (References)

1. **Yu, et al. (2025).** _A compact gesture-sensing glove for digital twin of hand motion and robot teleoperation._ (Ý tưởng dùng mạng nơ-ron nhẹ để ước lượng góc khớp thời gian thực cho Digital Twin Unity.)
2. **Cerveri, P., De Momi, E., Lopomo, N., Baud-Bovy, G., Barros, R. M. L., & Ferrigno, G. (2007).** _Finger kinematic modeling and real-time hand motion estimation._ Annals of Biomedical Engineering, 35(11), 1989–2002.
3. **Zhang, F., et al. (2020).** _MediaPipe Hands: On-device Real-time Hand Tracking._ CVPR Workshop (Google Research).
4. **Paszke, A., et al. (2019).** _PyTorch: An Imperative Style, High-Performance Deep Learning Library._ NeurIPS.
