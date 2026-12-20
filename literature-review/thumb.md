## Phần I: Hệ thống Ký hiệu Toán học (Mathematical Notations)

### 1. Tập điểm mốc 3D trong hệ quy chiếu cổ tay (`VirtualRootFrame`)

- $\mathbf{p}_{\text{wrist}} \in \mathbb{R}^3$: Gốc cổ tay (`Landmark 0`).
- $\mathbf{p}_{\text{cmc}} \in \mathbb{R}^3$: Mốc bề mặt khớp cổ–bàn tay ngón cái (`Landmark 1` — _Trapeziometacarpal / CMC_).
- $\mathbf{p}_{\text{mcp}} \in \mathbb{R}^3$: Mốc bề mặt khớp bàn–ngón tay ngón cái (`Landmark 2` — _1st MCP_).
- $\mathbf{p}_{\text{ip}} \in \mathbb{R}^3$: Mốc bề mặt khớp liên đốt ngón cái (`Landmark 3` — _Interphalangeal / IP_).
- $\mathbf{p}_{\text{tip}} \in \mathbb{R}^3$: Đầu mút ngón cái (`Landmark 4` — _Thumb Tip_).
- $\mathbf{p}_{\text{idx\_mcp}}, \mathbf{p}_{\text{pnk\_mcp}} \in \mathbb{R}^3$: Tâm khớp `MCP` đã hiệu chuẩn của ngón trỏ (`Index`) và ngón út (`Pinky`) dùng để xác định mặt phẳng ngang lòng bàn tay.

### 2. Tâm xoay hiệu chuẩn (`CoR`) & Chiều dài đốt xương (`Anthropometric Model`)

- $\mathbf{c}_{\text{cmc}}, \mathbf{c}_{\text{mcp}}, \mathbf{c}_{\text{ip}} \in \mathbb{R}^3$: Tâm xoay giải phẫu (_Center of Rotation_) sau khi tịnh tiến từ mốc bề mặt vào lõi khớp.
- $d_{\text{cmc}}, d_{\text{mcp}}, d_{\text{ip}} \in \mathbb{R}^+$: Độ dày giải phẫu tại 3 khớp ngón cái (từ dữ liệu nhân trắc học).
- $L_{\text{meta}}, L_{\text{prox}}, L_{\text{dist}} \in \mathbb{R}^+$: Chiều dài bất biến đã hiệu chuẩn của 3 đốt ngón cái (_1st Metacarpal_, _Proximal Phalanx_, _Distal Phalanx_).
- $\eta_{\text{hollister}} = 0.125$: Tỷ lệ lệch trục Dạng/Khép dọc theo xương bàn 1 theo thực nghiệm của _Hollister et al. (1992)_.

### 3. Hệ trục tọa độ trực giao thuận tay phải ($SO(3)$) & Góc khớp

- $\mathbf{R}_{\text{trap}} = [\hat{\mathbf{x}}_{\text{trap}}, \hat{\mathbf{y}}_{\text{trap}}, \hat{\mathbf{z}}_{\text{trap}}] \in SO(3)$: Khung tham chiếu gốc của xương thang (_Trapezium / Thumb Base Frame_) đi thẳng từ cổ tay ra khớp `CMC` (theo _Wu et al., 2005_ & _Buchholz & Armstrong, 1992_).
- $\mathbf{R}_{\text{meta}}, \mathbf{R}_{\text{prox}}, \mathbf{R}_{\text{dist}} \in SO(3)$: Hệ trục cục bộ gắn trên 3 đốt ngón cái (quy ước nhất quán với codebase của bạn: $+\hat{\mathbf{z}}$ dọc theo trục xương hướng ra đầu ngón, $+\hat{\mathbf{y}}$ hướng ra mặt mu ngón cái, $+\hat{\mathbf{x}}$ là trục xoay gập/duỗi thuận tay phải).
- $\boldsymbol{\theta}_{\text{thumb}} = [\theta_{\text{cmc\_fe}}, \theta_{\text{cmc\_aa}}, \theta_{\text{mcp\_fe}}, \theta_{\text{ip\_fe}}]^T \in \mathbb{R}^4$: 4 bậc tự do giải phẫu của ngón cái.

---

## Phần II: Lộ trình Triển khai Step-by-Step & Công thức Chuyển hóa

### Bước 1: Dựng Hệ trục Cục bộ cho 3 đốt ngón cái (`VirtualLocalFrame`)

Tương tự 4 ngón dài (_Cerveri et al., 2007_), ta dựng hệ trục cục bộ cho 3 đốt xương: `metacarpal` ($k=1$: `CMC -> MCP`), `proximal` ($k=2$: `MCP -> IP`), `distal` ($k=3$: `IP -> TIP`).

1. **Vector đốt xương và trục dọc $\hat{\mathbf{z}}_k$:**

$$\mathbf{v}_1 = \mathbf{p}_{\text{mcp}} - \mathbf{p}_{\text{cmc}}, \quad \mathbf{v}_2 = \mathbf{p}_{\text{ip}} - \mathbf{p}_{\text{mcp}}, \quad \mathbf{v}_3 = \mathbf{p}_{\text{tip}} - \mathbf{p}_{\text{ip}}$$

$$\hat{\mathbf{z}}_k = \frac{\mathbf{v}_k}{\Vert{}\mathbf{v}_k\Vert{}}, \quad k \in \{1, 2, 3\}$$

2. **Trục xoay gập/duỗi cục bộ $\hat{\mathbf{x}}_k$ và trục pháp tuyến mu ngón $\hat{\mathbf{y}}_k$:**

- Với $k \in \{1, 2\}$, nếu góc gập đủ lớn ($\Vert{}\mathbf{v}_k \times \mathbf{v}_{k+1}\Vert{} > \epsilon$), mặt phẳng uốn cong của ngón cái xác định trục xoay $\hat{\mathbf{x}}_k$:

$$\hat{\mathbf{x}}_k = \text{sign} \cdot \frac{\mathbf{v}_k \times \mathbf{v}_{k+1}}{\Vert{}\mathbf{v}_k \times \mathbf{v}_{k+1}\Vert{}}$$

_(Lưu ý: Hệ số $\text{sign} \in \{+1, -1\}$ được khóa theo quy tắc bàn tay phải sao cho khi ngón cái gập vào lòng bàn tay, chiều xoay quanh $+\hat{\mathbf{x}}_k$ là dương)._

- Khi ngón cái duỗi thẳng ($\Vert{}\mathbf{v}_k \times \mathbf{v}_{k+1}\Vert{} \le \epsilon$), kế thừa trục $\hat{\mathbf{x}}$ từ đốt liền kề và chiếu trực giao với $\hat{\mathbf{z}}_k$ (tương tự cơ chế fallback của 4 ngón dài).
- Với đốt xa ($k=3$), kế thừa trục $\hat{\mathbf{x}}_2$ chiếu vuông góc với $\hat{\mathbf{z}}_3$:

$$\hat{\mathbf{x}}_3 = \frac{\hat{\mathbf{x}}_2 - (\hat{\mathbf{x}}_2 \cdot \hat{\mathbf{z}}_3)\hat{\mathbf{z}}_3}{\Vert{}\hat{\mathbf{x}}_2 - (\hat{\mathbf{x}}_2 \cdot \hat{\mathbf{z}}_3)\hat{\mathbf{z}}_3\Vert{}}$$

- Hoàn thiện tam diện thuận tay phải:

$$\hat{\mathbf{y}}_k = \hat{\mathbf{z}}_k \times \hat{\mathbf{x}}_k$$

---

### Bước 2: Hiệu chuẩn Tâm xoay (`CoR`), Trục xoay (`AoR`) & Chiều dài xương

1. **Tịnh tiến tâm xoay `CoR` theo bề dày giải phẫu (_Cerveri Eq. 1_ & _Buchholz, 1989_):**
   Dịch chuyển điểm mốc bề mặt vào tâm khớp theo hướng ngược trục mu ngón ($-\hat{\mathbf{y}}_k$, tức hướng vào lòng/đệm thịt ngón cái):

$$\mathbf{c}_{\text{cmc}} = \mathbf{p}_{\text{cmc}} - \frac{d_{\text{cmc}}}{2}\hat{\mathbf{y}}_1, \quad \mathbf{c}_{\text{mcp}} = \mathbf{p}_{\text{mcp}} - \frac{d_{\text{mcp}}}{2}\hat{\mathbf{y}}_2, \quad \mathbf{c}_{\text{ip}} = \mathbf{p}_{\text{ip}} - \frac{d_{\text{ip}}}{2}\hat{\mathbf{y}}_3$$

2. **Định nghĩa Trục xoay (`AoR`) cho 4 DoF:**

- **Khớp CMC (2 DoF):** Tâm tại $\mathbf{c}_{\text{cmc}}$; trục FE là $\hat{\mathbf{x}}_{\text{trap}}$, trục AA là $\hat{\mathbf{y}}_{\text{meta}}$.
- **Khớp MCP (1 DoF):** Tâm tại $\mathbf{c}_{\text{mcp}}$; trục FE là $\hat{\mathbf{x}}_{\text{meta}}$.
- **Khớp IP (1 DoF):** Tâm tại $\mathbf{c}_{\text{ip}}$; trục FE là $\hat{\mathbf{x}}_{\text{meta}}$ (hoặc $\hat{\mathbf{x}}_2$).

3. **Hiệu chuẩn chiều dài 3 đốt xương (`AnthropometricModel`):**
   Thu thập phân phối khoảng cách Euclide trong giai đoạn calibration và lấy trung vị (hoặc tâm cụm 1D) để khóa hằng số:

$$L_{\text{meta}} = \text{median}\left(\Vert{}\mathbf{c}_{\text{mcp}} - \mathbf{c}_{\text{cmc}}\Vert{}\right), \quad L_{\text{prox}} = \text{median}\left(\Vert{}\mathbf{c}_{\text{ip}} - \mathbf{c}_{\text{mcp}}\Vert{}\right), \quad L_{\text{dist}} = \text{median}\left(\Vert{}\mathbf{p}_{\text{tip}} - \mathbf{c}_{\text{ip}}\Vert{}\right)$$

---

### Bước 3: Dựng Khung tham chiếu gốc Xương thang $\mathbf{R}_{\text{trap}}$ (_Wu et al., 2005_ & _Buchholz, 1992_)

Khung này đi thẳng từ cổ tay $\mathbf{p}_{\text{wrist}}$ ra tâm khớp $\mathbf{c}_{\text{cmc}}$ (không dùng chung $\mathbf{R}_{\text{palm}}$ của 4 ngón dài):

1. **Trục dọc $\hat{\mathbf{z}}_{\text{trap}}$ (hướng cổ tay $\rightarrow$ xương thang/CMC):**

$$\hat{\mathbf{z}}_{\text{trap}} = \frac{\mathbf{c}_{\text{cmc}} - \mathbf{p}_{\text{wrist}}}{\Vert{}\mathbf{c}_{\text{cmc}} - \mathbf{p}_{\text{wrist}}\Vert{}}$$

2. **Khung trung gian trước khi xoay sấp (chiếu từ trục ngang bàn tay $\mathbf{u}_{\text{lat}} = \frac{\mathbf{p}_{\text{pnk\_mcp}} - \mathbf{p}_{\text{idx\_mcp}}}{\Vert{}\mathbf{p}_{\text{pnk\_mcp}} - \mathbf{p}_{\text{idx\_mcp}}\Vert{}}$):**

$$\hat{\mathbf{x}}_0 = \frac{\mathbf{u}_{\text{lat}} - (\mathbf{u}_{\text{lat}} \cdot \hat{\mathbf{z}}_{\text{trap}})\hat{\mathbf{z}}_{\text{trap}}}{\Vert{}\mathbf{u}_{\text{lat}} - (\mathbf{u}_{\text{lat}} \cdot \hat{\mathbf{z}}_{\text{trap}})\hat{\mathbf{z}}_{\text{trap}}\Vert{}}, \quad \hat{\mathbf{y}}_0 = \hat{\mathbf{z}}_{\text{trap}} \times \hat{\mathbf{x}}_0$$

3. **Xoay sấp giải phẫu của xương thang (Trapezial Pronation Offset $\alpha_{\text{pron}}$):**
   Theo _Cooney et al. (1981)_ / _Buchholz & Armstrong (1992)_, mặt phẳng xương thang xoay sấp vào trong lòng bàn tay một góc cố định $\alpha_{\text{pron}}$ quanh trục $\hat{\mathbf{z}}_{\text{trap}}$ (tay phải dương, tay trái âm). Lưu ý: _Cerveri et al. (2007)_ cho thấy giá trị thực nghiệm _in-vivo_ $\alpha_{\text{pron}} \approx 62^\circ \dots 69^\circ$ giúp giảm >35% sai số so với khoảng tài liệu cũ $42^\circ \dots 48^\circ$:

$$\hat{\mathbf{x}}_{\text{trap}} = \cos(\alpha_{\text{pron}})\hat{\mathbf{x}}_0 + \sin(\alpha_{\text{pron}})\hat{\mathbf{y}}_0$$

$$\hat{\mathbf{y}}_{\text{trap}} = -\sin(\alpha_{\text{pron}})\hat{\mathbf{x}}_0 + \cos(\alpha_{\text{pron}})\hat{\mathbf{y}}_0$$

$$\mathbf{R}_{\text{trap}} = \begin{bmatrix} \hat{\mathbf{x}}_{\text{trap}} & \hat{\mathbf{y}}_{\text{trap}} & \hat{\mathbf{z}}_{\text{trap}} \end{bmatrix}$$

---

### Bước 4: Khử xoay xoắn (Zero-Roll) & Tính 4 Góc khớp (`AnglesComputation`)

1. **Dựng ma trận xoay xương bàn 1 không xoay xoắn ($\mathbf{R}_{\text{meta}}$):**
   Dùng chung hàm `build_zero_roll_proximal_frame` trong class cha `Kinematics`:

$$\hat{\mathbf{z}}_{\text{meta}} = \frac{\mathbf{c}_{\text{mcp}} - \mathbf{c}_{\text{cmc}}}{\Vert{}\mathbf{c}_{\text{mcp}} - \mathbf{c}_{\text{cmc}}\Vert{}}$$

$$\hat{\mathbf{x}}_{\text{meta}} = \frac{\hat{\mathbf{x}}_{\text{trap}} - (\hat{\mathbf{x}}_{\text{trap}} \cdot \hat{\mathbf{z}}_{\text{meta}})\hat{\mathbf{z}}_{\text{meta}}}{\Vert{}\hat{\mathbf{x}}_{\text{trap}} - (\hat{\mathbf{x}}_{\text{trap}} \cdot \hat{\mathbf{z}}_{\text{meta}})\hat{\mathbf{z}}_{\text{meta}}\Vert{}}, \quad \hat{\mathbf{y}}_{\text{meta}} = \hat{\mathbf{z}}_{\text{meta}} \times \hat{\mathbf{x}}_{\text{meta}}$$

$$\mathbf{R}_{\text{meta}} = \begin{bmatrix} \hat{\mathbf{x}}_{\text{meta}} & \hat{\mathbf{y}}_{\text{meta}} & \hat{\mathbf{z}}_{\text{meta}} \end{bmatrix}$$

2. **Tính 2 góc khớp CMC ($\theta_{\text{cmc\_fe}}, \theta_{\text{cmc\_aa}}$) bằng phân rã Euler Intrinsic $X\text{-}Y$:**

$$\mathbf{R}_{\text{rel}} = \mathbf{R}_{\text{trap}}^T \mathbf{R}_{\text{meta}}$$

$$\theta_{\text{cmc\_aa}} = \text{atan2}\left(R_{\text{rel}}[0, 2], \sqrt{R_{\text{rel}}[0, 0]^2 + R_{\text{rel}}[0, 1]^2}\right)$$

$$\theta_{\text{cmc\_fe}} = \text{atan2}\left(-R_{\text{rel}}[1, 2], R_{\text{rel}}[2, 2]\right)$$

3. **Tính góc khớp bản lề 1-DoF cho MCP ($\theta_{\text{mcp\_fe}}$) và IP ($\theta_{\text{ip\_fe}}$):**
   Chiếu các vector đốt xương lên mặt phẳng vuông góc với trục $\hat{\mathbf{x}}_{\text{meta}}$:

$$\mathbf{u}_1 = \mathbf{c}_{\text{mcp}} - \mathbf{c}_{\text{cmc}}, \quad \mathbf{u}_2 = \mathbf{c}_{\text{ip}} - \mathbf{c}_{\text{mcp}}, \quad \mathbf{u}_3 = \mathbf{p}_{\text{tip}} - \mathbf{c}_{\text{ip}}$$

Với mỗi cặp $(\mathbf{u}_j, \mathbf{u}_{j+1})$ ($j=1$ cho `MCP`, $j=2$ cho `IP`):

$$\tilde{\mathbf{u}}_j = \frac{\mathbf{u}_j - (\mathbf{u}_j \cdot \hat{\mathbf{x}}_{\text{meta}})\hat{\mathbf{x}}_{\text{meta}}}{\Vert{}\mathbf{u}_j - (\mathbf{u}_j \cdot \hat{\mathbf{x}}_{\text{meta}})\hat{\mathbf{x}}_{\text{meta}}\Vert{}}, \quad \tilde{\mathbf{u}}_{j+1} = \frac{\mathbf{u}_{j+1} - (\mathbf{u}_{j+1} \cdot \hat{\mathbf{x}}_{\text{meta}})\hat{\mathbf{x}}_{\text{meta}}}{\Vert{}\mathbf{u}_{j+1} - (\mathbf{u}_{j+1} \cdot \hat{\mathbf{x}}_{\text{meta}})\hat{\mathbf{x}}_{\text{meta}}\Vert{}}$$

$$\theta_{j,\text{fe}} = \text{atan2}\left((\tilde{\mathbf{u}}_j \times \tilde{\mathbf{u}}_{j+1}) \cdot \hat{\mathbf{x}}_{\text{meta}}, \; \tilde{\mathbf{u}}_j \cdot \tilde{\mathbf{u}}_{j+1}\right)$$

---

### Bước 5: Ràng buộc Chức năng (`FunctionalConstraints`) & Khôi phục Che khuất (`OcclusionRecovery`)

1. **Giới hạn tầm vận động (`ROM Limits` theo _Buchholz & Armstrong, 1992_):**
   Kẹp giá trị góc vào vùng giải phẫu hợp lệ trước khi lọc làm mượt FIR:

$$\theta_{\text{cmc\_fe}} \in [-15^\circ, 60^\circ], \quad \theta_{\text{cmc\_aa}} \in [-10^\circ, 60^\circ], \quad \theta_{\text{mcp\_fe}} \in [-10^\circ, 65^\circ], \quad \theta_{\text{ip\_fe}} \in [-15^\circ, 80^\circ]$$

2. **Khôi phục che khuất (`OcclusionRecovery` mở rộng từ _Cerveri Fig. 5b, 5d_):**

- **Nhánh 5d (Đầu ngón `TIP` bị co ngắn/kéo dài ảo):** Nếu $\vert{}\Vert{}\mathbf{p}_{\text{tip}} - \mathbf{c}_{\text{ip}}\Vert{} - L_{\text{dist}}\vert{} > \tau_{\text{err}}$ (ví dụ $5\text{ mm}$), chiếu lại đầu ngón:

$$\hat{\mathbf{p}}_{\text{tip}} = \mathbf{c}_{\text{ip}} + L_{\text{dist}} \frac{\mathbf{p}_{\text{tip}} - \mathbf{c}_{\text{ip}}}{\Vert{}\mathbf{p}_{\text{tip}} - \mathbf{c}_{\text{ip}}\Vert{}}$$

- **Nhánh 5b (Khớp trung gian `MCP` hoặc `IP` bị che khuất):** Giải bài toán giao hai mặt cầu tâm tại hai khớp liền kề với bán kính là chiều dài 2 đốt xương đã hiệu chuẩn ($L_{\text{meta}}, L_{\text{prox}}$ hoặc $L_{\text{prox}}, L_{\text{dist}}$) và chọn nghiệm nằm về phía mu ngón cái ($+\hat{\mathbf{y}}_{\text{meta}}$).

---

### Bước 6: Kiểm chứng Động học Thuận (`ForwardKinematics` — _Cerveri Eq. 5_ + _Hollister Offset_)

Tái tạo vị trí 3D của $\hat{\mathbf{c}}_{\text{mcp}}, \hat{\mathbf{c}}_{\text{ip}}, \hat{\mathbf{p}}_{\text{tip}}$ xuất phát từ tâm khớp $\mathbf{c}_{\text{cmc}}$ và khung gốc $\mathbf{R}_{\text{trap}}$:

1. **Chuỗi ma trận xoay đồng nhất:**

$$\mathbf{R}_{01} = \mathbf{R}_{\text{trap}} \mathbf{R}_x(\theta_{\text{cmc\_fe}}) \mathbf{R}_y(\theta_{\text{cmc\_aa}})$$

$$\mathbf{R}_{02} = \mathbf{R}_{01} \mathbf{R}_x(\theta_{\text{mcp\_fe}})$$

$$\mathbf{R}_{03} = \mathbf{R}_{02} \mathbf{R}_x(\theta_{\text{ip\_fe}})$$

2. **Tái tạo tọa độ 3D các đầu khớp (kèm tùy chọn offset lệch trục Hollister $\eta_{\text{hollister}} \in \{0, 0.125\}$):**

$$\hat{\mathbf{c}}_{\text{mcp}} = \mathbf{c}_{\text{cmc}} + \mathbf{R}_{01} \begin{bmatrix} 0 \\ 0 \\ L_{\text{meta}} \end{bmatrix}$$

$$\hat{\mathbf{c}}_{\text{ip}} = \hat{\mathbf{c}}_{\text{mcp}} + \mathbf{R}_{02} \begin{bmatrix} 0 \\ 0 \\ L_{\text{prox}} \end{bmatrix}$$

$$\hat{\mathbf{p}}_{\text{tip}} = \hat{\mathbf{c}}_{\text{ip}} + \mathbf{R}_{03} \begin{bmatrix} 0 \\ 0 \\ L_{\text{dist}} \end{bmatrix}$$

_(Ghi chú: Khi bật hiệu ứng lệch trục Hollister $\eta_{\text{hollister}} = 0.125$, phần dịch chuyển tại khớp CMC được tách thành $\mathbf{R}_{\text{trap}}\mathbf{R}_x(\theta_{\text{cmc\_fe}})\begin{bmatrix}0 \\ 0 \\ \eta L_{\text{meta}}\end{bmatrix} + \mathbf{R}_{01}\begin{bmatrix}0 \\ 0 \\ (1-\eta)L_{\text{meta}}\end{bmatrix}$ để mô phỏng đúng trục AA nằm cách đáy xương bàn $12.5\%$).\_

3. **Tính sai số kiểm chứng `RMSE`:**

$$\text{RMSE}_{\text{thumb}} = \sqrt{\frac{\Vert{}\hat{\mathbf{c}}_{\text{mcp}} - \mathbf{c}_{\text{mcp}}\Vert{}^2 + \Vert{}\hat{\mathbf{c}}_{\text{ip}} - \mathbf{c}_{\text{ip}}\Vert{}^2 + \Vert{}\hat{\mathbf{p}}_{\text{tip}} - \mathbf{p}_{\text{tip}}\Vert{}^2}{3}}$$

---

## Phần III: Danh sách File cần chạm vào trong Codebase của bạn

Để bạn dễ kiểm soát tiến độ khi tự code:

1. **`src/process/config/cfg.yaml`**: Thêm `"thumb"` vào `fingers_name`, thêm mapping đốt/khớp (`metacarpal: cmc`, `proximal: mcp`, `distal: ip`), `joint_thickness` của 3 khớp ngón cái, `cmc_cor_offset_ratio`, và `rom_limits_deg` cho 4 DoF của ngón cái.
2. **`src/process/base.py`**: Thêm helper `build_thumb_base_frame(...)` dựng $\mathbf{R}_{\text{trap}}$ từ `wrist_pt` và `index_mcp_pt` (proxy xương bàn 2 theo _Wu et al., 2005_ khi không có marker xương thang).
3. **`src/process/frame_builders/build_virtual_local_frame.py` & `src/process/anatomical_calibration/`**: Mở rộng vòng lặp hỗ trợ chuỗi 3 đốt của `thumb` (`CMC -> MCP -> IP -> TIP`) để tính `CoR`, `AoR` và chiều dài xương.
4. **`src/process/angles_computation/angles_computation.py` & `src/process/forward_kinematics/forward_kinematics.py`**: Nhánh xử lý `finger_name == "thumb"` dùng $\mathbf{R}_{\text{trap}}$ thay cho $\mathbf{R}_{\text{palm}}$.
5. **`src/visualizer/hand_3d_plotter.py`**: Vẽ thêm chuỗi xương thứ 5 (`thumb`) lên biểu đồ 3D để quan sát trực tiếp độ khít giữa khung đo được và khung FK.
