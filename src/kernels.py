"""
Triton kernels для KAN-Transformer — elementwise fusion.

Стратегия: Triton для memory-bound операций (tanh, полиномы, производные),
cuBLAS для compute-bound matmul. Так быстрее всего.

Кернелы:
- cheby_forward_fused: tanh(x) → cheby_flat [T0, T1, T2, T3] (без промежуточных)
- cheby_backward_fused: grad_cheby → grad_x (производные + tanh')
"""

import torch
import triton
import triton.language as tl


# ============================================================================
# FORWARD: tanh + Chebyshev polynomials → cheby_flat
# ============================================================================

@triton.jit
def _cheby_forward_kernel(
    x_ptr, output_ptr,
    in_features, degree,
    stride_x_batch, stride_x_feat,
    stride_out_batch, stride_out_feat,
    BLOCK_IN: tl.constexpr,
    DEGREE: tl.constexpr,
):
    """
    tanh(x) → [T0(x), T1(x), T2(x), T3(x)] concatenated.
    
    output layout: [N, in_features * (degree+1)]
    output[n, d * in_features + i] = T_d(tanh(x[n, i]))
    """
    pid_batch = tl.program_id(0)
    pid_in = tl.program_id(1)

    in_offsets = pid_in * BLOCK_IN + tl.arange(0, BLOCK_IN)

    # Загружаем x
    x_ptrs = x_ptr + pid_batch * stride_x_batch + in_offsets * stride_x_feat
    x_vals = tl.load(x_ptrs, mask=in_offsets < in_features, other=0.0)

    # tanh
    x_tanh = x_vals  # tanh уже применён на входе
    # Если нужно tanh внутри: x_tanh = tl.math.tanh(x_vals) (пока нет в Triton)

    # Полиномы Чебышева (unrolled)
    T0 = x_tanh * 0.0 + 1.0
    T1 = x_tanh
    T2 = T1 * 0.0
    T3 = T1 * 0.0
    if DEGREE >= 2:
        T2 = 2.0 * x_tanh * T1 - T0
    if DEGREE >= 3:
        T3 = 2.0 * x_tanh * T2 - T1

    # Сохраняем каждый T_d
    for d in range(DEGREE + 1):
        if d == 0:
            t_val = T0
        elif d == 1:
            t_val = T1
        elif d == 2:
            t_val = T2
        else:
            t_val = T3

        out_ptrs = (
            output_ptr
            + pid_batch * stride_out_batch
            + (d * in_features + in_offsets) * stride_out_feat
        )
        tl.store(out_ptrs, t_val, mask=in_offsets < in_features)


def cheby_forward_fused(x_tanh: torch.Tensor, degree: int) -> torch.Tensor:
    """
    Fused: tanh(x) → Chebyshev polynomials → cheby_flat.
    
    Args:
        x_tanh: [N, in_features] (уже после tanh)
        degree: степень полинома
    Returns:
        cheby_flat: [N, in_features * (degree+1)]
    """
    N, in_features = x_tanh.shape
    output = torch.empty(N, in_features * (degree + 1), device=x_tanh.device, dtype=x_tanh.dtype)

    BLOCK_IN = min(128, in_features)
    grid = (N, triton.cdiv(in_features, BLOCK_IN))

    _cheby_forward_kernel[grid](
        x_tanh, output,
        in_features, degree,
        x_tanh.stride(0), x_tanh.stride(1),
        output.stride(0), output.stride(1),
        BLOCK_IN=BLOCK_IN,
        DEGREE=degree,
    )

    return output


# ============================================================================
# BACKWARD: grad_cheby → grad_x (fused derivatives + tanh')
# ============================================================================

@triton.jit
def _cheby_backward_kernel(
    grad_ptr, x_ptr, output_ptr,
    in_features, degree,
    stride_g_batch, stride_g_feat, stride_g_deg,
    stride_x_batch, stride_x_feat,
    stride_out_batch, stride_out_feat,
    BLOCK_IN: tl.constexpr,
    DEGREE: tl.constexpr,
):
    """
    grad_cheby [N, in_features, degree+1] → grad_x [N, in_features].
    
    grad_x = sum_{d=0}^{DEGREE} grad_cheby[:, :, d] * T_d'(tanh(x)) * (1 - tanh²(x))
    
    Производные:
    T0' = 0
    T1' = 1
    T2' = 4x
    T3' = 12x² - 3
    """
    pid_batch = tl.program_id(0)
    pid_in = tl.program_id(1)

    in_offsets = pid_in * BLOCK_IN + tl.arange(0, BLOCK_IN)
    mask_in = in_offsets < in_features

    # Загружаем x
    x_ptrs = x_ptr + pid_batch * stride_x_batch + in_offsets * stride_x_feat
    x_vals = tl.load(x_ptrs, mask=mask_in, other=0.0)

    # tanh'(x) = 1 - tanh²(x)
    tanh_deriv = 1.0 - x_vals * x_vals

    # Суммируем производные по всем степеням
    acc = tl.zeros([BLOCK_IN], dtype=tl.float32)

    for d in range(DEGREE + 1):
        # Загружаем grad для этой степени
        g_ptrs = (
            grad_ptr
            + pid_batch * stride_g_batch
            + in_offsets * stride_g_feat
            + d * stride_g_deg
        )
        g_val = tl.load(g_ptrs, mask=mask_in, other=0.0)

        # Производная T_d'(x)
        if d == 0:
            d_deriv = x_vals * 0.0
        elif d == 1:
            d_deriv = x_vals * 0.0 + 1.0
        elif d == 2:
            d_deriv = 4.0 * x_vals
        else:  # d == 3
            d_deriv = 12.0 * x_vals * x_vals - 3.0

        acc += g_val * d_deriv

    # Умножаем на tanh'(x)
    result = acc * tanh_deriv

    # Сохраняем
    out_ptrs = output_ptr + pid_batch * stride_out_batch + in_offsets * stride_out_feat
    tl.store(out_ptrs, result, mask=mask_in)


def cheby_backward_fused(
    grad_cheby: torch.Tensor, x_tanh: torch.Tensor, degree: int
) -> torch.Tensor:
    """
    Fused backward: grad_cheby → grad_x.
    
    grad_cheby: [N, in_features, degree+1] — градиент по cheby_flat
    x_tanh: [N, in_features] — tanh(x)
    degree: степень полинома
    
    Returns: grad_x [N, in_features]
    """
    N, in_features = x_tanh.shape
    output = torch.empty(N, in_features, device=x_tanh.device, dtype=x_tanh.dtype)

    BLOCK_IN = min(128, in_features)
    grid = (N, triton.cdiv(in_features, BLOCK_IN))

    _cheby_backward_kernel[grid](
        grad_cheby, x_tanh, output,
        in_features, degree,
        grad_cheby.stride(0), grad_cheby.stride(1), grad_cheby.stride(2),
        x_tanh.stride(0), x_tanh.stride(1),
        output.stride(0), output.stride(1),
        BLOCK_IN=BLOCK_IN,
        DEGREE=degree,
    )

    return output


# ============================================================================
# АВТОМАТИЧЕСКОЕ ПРИМЕНЕНИЕ: заменяет стандартный forward/backward в модели
# ============================================================================

class FastChebyKANFunction(torch.autograd.Function):
    """
    KAN слой с Triton-ускорением.
    Forward: tanh → Triton cheby_flat → cuBLAS matmul
    Backward: cuBLAS matmul → Triton derivative → grad_x
    """

    @staticmethod
    def forward(ctx, x, weight, degree):
        ctx.save_for_backward(x, weight)
        ctx.degree = degree

        in_features = weight.shape[1] // (degree + 1)
        orig_shape = x.shape
        x_flat = x.reshape(-1, in_features)

        # tanh + Chebyshev через Triton (без промежуточных тензоров)
        x_tanh = torch.tanh(x_flat)
        cheby_flat = cheby_forward_fused(x_tanh, degree)

        # Matmul через cuBLAS (быстрее Triton для matmul)
        out = cheby_flat @ weight.T

        return out.reshape(*orig_shape[:-1], weight.shape[0])

    @staticmethod
    def backward(ctx, grad_output):
        x, weight = ctx.saved_tensors
        degree = ctx.degree
        in_features = weight.shape[1] // (degree + 1)

        # Каст в float32 для стабильности (поддерживает bfloat16 на входе)
        grad_output_f32 = grad_output.reshape(-1, weight.shape[0]).to(torch.float32)
        x_f32 = x.reshape(-1, in_features).to(torch.float32)
        x_tanh = torch.tanh(x_f32)

        # grad_weight через cuBLAS
        cheby_flat = cheby_forward_fused(x_tanh, degree)
        grad_weight = grad_output_f32.T @ cheby_flat

        # grad_cheby через cuBLAS
        grad_cheby = grad_output_f32 @ weight  # [N, in_features * (degree+1)]
        grad_cheby = grad_cheby.view(-1, in_features, degree + 1)

        # grad_x через Triton (fused derivative)
        grad_x = cheby_backward_fused(grad_cheby, x_tanh, degree)
        grad_x = grad_x.reshape(*grad_output.shape[:-1], in_features)

        return grad_x, grad_weight.to(weight.dtype), None


def triton_fast_kan(x: torch.Tensor, weight: torch.Tensor, degree: int) -> torch.Tensor:
    """
    Быстрый KAN forward с Triton elementwise fusion + cuBLAS matmul.
    Используется как замена стандартного F.linear в FastChebyKANLayer.
    """
    if x.is_cuda and triton.runtime.driver.active:
        return FastChebyKANFunction.apply(x, weight, degree)
    else:
        # Fallback
        in_features = weight.shape[1] // (degree + 1)
        x_tanh = torch.tanh(x.reshape(-1, in_features))
        cheby = [torch.ones_like(x_tanh), x_tanh]
        for _ in range(2, degree + 1):
            cheby.append(2.0 * x_tanh * cheby[-1] - cheby[-2])
        cheby_flat = torch.cat(cheby, dim=-1)
        out = cheby_flat @ weight.T
        return out.reshape(*x.shape[:-1], weight.shape[0])


# ============================================================================
# БЕНЧМАРК
# ============================================================================

def benchmark():
    """Сравнение: Triton fusion vs стандартный PyTorch."""
    import time

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Бенчмарк KAN kernel (elementwise fusion) на {device}")
    print("=" * 70)

    configs = [
        (256, 256, 3, 2, 384),   # baseline
        (512, 512, 3, 2, 384),   # новый d_model
        (512, 1024, 3, 2, 384),  # FFN in
        (1024, 512, 3, 2, 384),  # FFN out
        (512, 8192, 3, 2, 384),  # lm_head
    ]

    for in_feat, out_feat, degree, batch, seq_len in configs:
        N = batch * seq_len
        x_native = torch.randn(N, in_feat, device=device, dtype=torch.float32, requires_grad=True)
        w_native = torch.randn(out_feat, in_feat * (degree + 1), device=device, dtype=torch.float32, requires_grad=True)
        x_triton = x_native.detach().clone().requires_grad_()
        w_triton = w_native.detach().clone().requires_grad_()
        grad = torch.randn(N, out_feat, device=device)

        # --- NATIVE: forward + backward (один шаг) ---
        torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(50):
            x_tanh = torch.tanh(x_native)
            cheby = [torch.ones_like(x_tanh), x_tanh]
            for _ in range(2, degree + 1):
                cheby.append(2 * x_tanh * cheby[-1] - cheby[-2])
            cheby_flat = torch.cat(cheby, dim=-1)
            out = cheby_flat @ w_native.T
            loss = out.pow(2).sum()  # fake loss для backward
            loss.backward()
        torch.cuda.synchronize()
        t_native = (time.time() - t0) / 50

        # --- TRITON: forward + backward (один шаг) ---
        torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(50):
            out = triton_fast_kan(x_triton, w_triton, degree)
            loss = out.pow(2).sum()
            loss.backward()
        torch.cuda.synchronize()
        t_triton = (time.time() - t0) / 50

        # Проверка точности (сравниваем градиенты одного шага)
        err_x = (x_native.grad - x_triton.grad).abs().max().item()
        err_w = (w_native.grad - w_triton.grad).abs().max().item()

        speedup = t_native / t_triton
        print(f"  {in_feat:>4d}→{out_feat:<4d} deg={degree}: "
              f"native {t_native*1000:.3f}ms, triton {t_triton*1000:.3f}ms, "
              f"x{speedup:.2f} | err_x={err_x:.2e} err_w={err_w:.2e}")


if __name__ == "__main__":
    benchmark()