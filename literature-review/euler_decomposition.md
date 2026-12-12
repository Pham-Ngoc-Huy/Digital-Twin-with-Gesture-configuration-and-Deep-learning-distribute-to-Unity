# Euler Decomposition (Phân rã Euler):

## 1. Định nghĩa:

`Euler Decomposition` (Phân rã Euler) là bài toán ngược của phép xoay 3D: cho trước 1 ma trận xoay $R$ $\in$ $SO(3)$ biểu diễn hướng cuối cùng của một vật thể

- Ta tìm chuỗi 3 góc xoay tuần tự ($\theta_{1}$, $\theta_{2}$, $\theta_{3}$) quanh các trục toạ độ theo 1 thứ tự quy ước để tạo ra đúng ma trận R (rotation matrix) đó.

- Ma trận xoay (R) có tới **9 phần tử** nhưng chỉ có 3 Dof. `Euler Decomposition` nén 9 con số đó về đúng 3 góc vật lí, ví dụ:

  - Trong điều khiển bay:

    - Roll, Pitch, Yaw

  - Trong cơ sinh học:
    - AA, FE, Axis Twist

để gắn trực tiếp vào từng động cơ hoặc từng khớp

## 2. Nguyên lí cốt lõi:

### 2.1 Tính không giao hoán

Trong không gian 3D, thứ tự xoay quyết định kết quả cuối cùng, không có khái niệm góc `Euler chung chung`:

```math
R_{x}(\alpha) \cdot R_{y}(\beta) \ne R_{y}(\beta) \cdot R_{x}(\alpha)

```

> Phải luôn chỉ rõ quy ước thứ tụ (ví dụ: `XYZ`, `ZYX`, `YXZ`). Có tổng cộng 12 quy ước hợp lệ (6 quy ước Tait-Bryan dùng cả 3 trục khác nhau như XYZ, và 6 quy ước Proper Euler lặp lại trục đầu-cuối như ZXZ).

### 2.2 Xoay quanh trục động (Instrinsic) | Xoay quanh trục tĩnh (Extrinsic)

### 2.2.1 Instrinsic: _kí hiệu viết hoa_

Trục xoay gắn liền với vật thể. Khi xoay quanh X một góc $\theta_{1}$, hệ trục của vật thể bị nghiêng theo;

Bước tiếp theo - mới xoay quanh trục Y' mới vừa bị nghiêng đó

Rồi mới xoay quanh Z'' mới.

Về mặt toán học, phép xoay sau nhân bên phải phép xoáy trước

```math
    R = R_{x} (\theta{1}) \cdot R_{y} (\theta{2}) \cdot R_{z} (\theta{3})

```

### 2.2.2 Extrinsic: _kí hiệu viết thường_

Cả 3 phép xoay đều thực hiện quanh hệ trục cố định ban đầu (World/Base frame). Phép xoay sau nhân bên trái phép xoay trước

```math
R = R_{z}(\theta_{3}) \cdot R_{y}(\theta_{2}) \cdot R_{x}(\theta_{1})

```

**Tính chất đối ngẫu**: Xoay instrinsic theo thứ tự

```math
X \rightarrow Y' \rightarrow Z''
```

cho ra kết quả giống hệ xoay extrinsic theo thứ tự ngược lại

```math
z \rightarrow y \rightarrow x
```

## 3. Cơ chế rút trích góc (Tại sao dùng atan2 ?)

Ma trận kết quả R luôn có cấu trúc giải tích cố định.

Ví dụ với chuỗi `ínstrinsic ` XY (2-DoF) hoặc XYZ (3-DoF), ta luôn thấy:

1. Một phần tử đứng cô lập:

**Giải thích:** Trong ma trận xoay 3x3 chỉ chứa duy nhất 1 hàm lượng giác của góc xoay ở giữa ($\theta_{2}$), hoàn toàn không bị nhân dính với $\theta_{1}$ hay $\theta_{3}$.
