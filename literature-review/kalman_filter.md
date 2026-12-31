# Kalman Filter

## Covariance [Hiệp phương sai] - mối liên hệ giữa 2 đại lượng

```math
Cov(X, Y) =  \mathbb{E}[(X - \mu_{x})(Y - \mu_{y})]

```

**Notation:**

- $X$, $Y$: Random variable
- $\mu_{x}$: mean x
- $\mu_{y}$: mean t

**Tính chất**

- Cov > 0: X tăng thì Y có xu hướng tăng theo
- Cov < 0: X tăng thì Y có xu hướng giảm
- Cov = 0: Không có tương quan tuyến tính (và nếu cùng là Gaussian thì chúng hoàn toàn độc lập)
- Đặc biệt: Cov(X,X) = Var(X) = $\sigma^2$

Khi gom nhiều biến thành vector $x = [\theta, \omega]^T$, ta gom mọi phương sai và hiệp phương sai vào **Covariance Matrix** P:

```math
P = \begin{vmatrix}
Var(\theta) & Cov(\theta, \omega) \\
Cov(\omega, \theta) & Var(\omega)
\end{vmatrix}
```

> [!NOTE]
>
> Thứ tự biến trên `covariance matrix` ảnh hưởng bới thứ tự biến.
> Nếu mà mình đặt
>
> 1. $\theta$
> 2. $\omega$
> 3. $\sigma$

$\rightarrow$ **Matrix Arrangement Element:**

```math
P = \begin{bmatrix}
a_{11} & a_{12} & a_{13} \\
a_{21} & a_{22} & a_{23} \\
a_{31} & a_{32} & a_{33}
\end{bmatrix}
```

$\rightarrow$ **Apply to Measurement:**

```math
P = \begin{bmatrix}
Var(\theta) & Cov(\theta, \omega) & Cov(\theta, \sigma) \\
Cov(\omega, \theta) & Var(\omega) & Cov(\omega, \sigma) \\
Cov(\sigma, \theta) & Cov(\sigma, \omega) & Var(\sigma)
\end{bmatrix}
```

## Kalman Filter for 1D

## **Params:**

- $Q$: variance
- $R$:
- $z$: input parameter
- $p$:
- $q$:

## **Equation:**

**1. Predict**

```math
p_predict = p + q

```

---

## Adaptive Extended Kalman Filter (AEKF) — Triển khai trong Repo

Triển khai thực tế nằm tại `src/utils/kalman_filter.py` (class `ExtendKalmanFilter` và wrapper `HandAngleAEKF`), được gọi trong `src/pipeline/hand_processor.py` trước `HandUDPSender`.

### 1. Mô hình không gian trạng thái (Constant-Velocity)

Với mỗi bậc tự do của khớp ngón tay:

$$x_k = \begin{bmatrix} \theta_k \\ \omega_k \end{bmatrix}, \quad F_k = \begin{bmatrix} 1 & \Delta t \\ 0 & 1 \end{bmatrix}, \quad H = \begin{bmatrix} 1 & 0 \end{bmatrix}$$

### 2. Bước Dự đoán (Predict)

$$\hat{x}_{k|k-1} = F_k \hat{x}_{k-1}$$

$$P_{k|k-1} = F_k P_{k-1} F_k^T + Q_k$$

> Khi khớp bị che khuất (`is_valid = False` hoặc `z_k = None`), bộ lọc **chỉ chạy Predict** và giảm nhẹ vận tốc góc ($\omega_k \leftarrow 0.85\,\omega_k$) để tránh trôi góc vô hạn.

### 3. Bước Cập nhật (Update — Joseph Form)

$$d_k = z_k - H \hat{x}_{k|k-1} \quad (\text{innovation})$$

$$S_k = H P_{k|k-1} H^T + R_k, \quad K_k = P_{k|k-1} H^T S_k^{-1}$$

$$\hat{x}_k = \hat{x}_{k|k-1} + K_k d_k$$

$$P_k = (I - K_k H) P_{k|k-1} (I - K_k H)^T + K_k R_k K_k^T$$

Sử dụng **Joseph form** để đảm bảo $P_k$ luôn đối xứng và nửa xác định dương về mặt số học.

### 4. Cập nhật thích nghi hiệp phương sai nhiễu (`R_k`, `Q_k`)

Áp dụng phương pháp residual/innovation-based adaptive estimation với hệ số quên (forgetting factor) $\alpha \in (0, 1)$ (Akhlaghi et al., 2017):

$$\varepsilon_k = z_k - H \hat{x}_k \quad (\text{post-fit residual})$$

$$R_k = \text{clip}\!\left(\alpha R_{k-1} + (1 - \alpha)\bigl(\varepsilon_k^2 + H P_{k|k-1} H^T\bigr),\ R_{\min},\ R_{\max}\right)$$

$$Q_k = \text{clip}\!\left(\alpha Q_{k-1} + (1 - \alpha)\bigl(K_k d_k d_k^T K_k^T\bigr),\ Q_{\min},\ Q_{\max}\right)$$

- Khi tay **giữ yên** và nhiễu rung MediaPipe tăng: $\varepsilon_k$ lớn → $R_k$ tăng → bộ lọc làm mượt mạnh hơn.
- Khi tay **chuyển động nhanh**: innovation $d_k$ lớn → $Q_k$ tăng nhẹ → giảm độ trễ (lag).
- Cờ `kalman_filter.enabled` trong `src/process/config/cfg.yaml` cho phép bật/tắt để chạy thí nghiệm ablation **Raw vs. FIR-3 vs. AEKF**.

### 5. Tài liệu tham khảo (References)

1. **Welch, G., & Bishop, G. (1995/2006).** _An Introduction to the Kalman Filter._ Technical Report TR 95-041, Department of Computer Science, University of North Carolina at Chapel Hill. (Cơ sở phương trình Predict/Update và mô hình trạng thái tuyến tính.)
2. **Mehra, R. K. (1970).** _On the identification of variances and adaptive Kalman filtering._ IEEE Transactions on Automatic Control, 15(2), 175–184. (Nền tảng ước lượng thích nghi hiệp phương sai dựa trên innovation.)
3. **Akhlaghi, S., Zhou, N., & Huang, Z. (2017).** _Adaptive adjustment of noise covariance in Kalman filter for dynamic state estimation._ IEEE Power & Energy Society General Meeting (PESGM), 1–5. (Công thức cập nhật online $R_k$ từ post-fit residual $\varepsilon_k$ và $Q_k$ từ innovation $d_k$ với forgetting factor $\alpha$.)
4. **Cerveri, P., De Momi, E., Lopomo, N., Baud-Bovy, G., Barros, R. M. L., & Ferrigno, G. (2007).** _Finger kinematic modeling and real-time hand motion estimation._ Annals of Biomedical Engineering, 35(11), 1989–2002. (Ràng buộc sinh cơ học khớp tay và dải RoM dùng kèm bộ lọc.)
