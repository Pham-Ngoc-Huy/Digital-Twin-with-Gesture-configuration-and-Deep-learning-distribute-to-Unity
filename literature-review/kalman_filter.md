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
