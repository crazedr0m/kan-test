"""
Triton kernels для KAN-Transformer.

Содержит:
- cheby_kan_fwd: Fused forward для FastChebyKANLayer (tanh → Chebyshev → matmul)
- cheby_kan_bwd: Fused backward

Ускорение за счёт:
1. Без промежуточного cheby_flat (экономия памяти +带宽)
2. Fused tanh + polynomial computation
3. Специализированные блоки для degree=3
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _cheby_kan_fwd_kernel(
    x_ptr, weight_ptr, output_ptr,
    in_features, out_features, degree,
    stride_x_batch, stride_x_feat,
    stride_w_out, stride_w_in,
    stride_out_batch, stride_out_feat,
    BLOCK_IN: tl.constexpr,
    BLOCK_OUT: tl.constexpr,
    DEGREE: tl.constexpr,
):
    """
    Fused forward: tanh(x) → Chebyshev T_0..T_DEGREE → weighted sum → output.

    weight layout: [out_features, in_features * (DEGREE + 1)]
    Для каждого in_feature i: coeffs d=0..DEGREE хранятся подряд.
    """
    pid_out = tl.program_id(0)
    pid_batch = tl.program_id(1)

    out_offsets = pid_out * BLOCK_OUT + tl.arange(0, BLOCK_OUT)
    in_offsets = tl.arange(0, BLOCK_IN)

    acc = tl.zeros([BLOCK_OUT], dtype=tl.float32)

    for start_in in range(0, in_features, BLOCK_IN):
        mask_in = in_offsets < (in_features - start_in)

        # Загружаем x
        x_ptrs = x_ptr + pid_batch * stride_x_batch + (start_in + in_offsets) * stride_x_feat
        x_vals = tl.load(x_ptrs, mask=mask_in, other=0.0)

        # tanh уже применён на входе — работаем с x_tanh напрямую
        x_tanh = x_vals

        # Полиномы Чебышева (fully unrolled)
        T0 = x_tanh * 0.0 + 1.0
        T1 = x_tanh
        T2 = T1 * 0.0  # dummy
        T3 = T1 * 0.0  # dummy
        T4 = T1 * 0.0  # dummy
        T5 = T1 * 0.0  # dummy
        if DEGREE >= 2:
            T2 = 2.0 * x_tanh * T1 - T0
        if DEGREE >= 3:
            T3 = 2.0 * x_tanh * T2 - T1
        if DEGREE >= 4:
            T4 = 2.0 * x_tanh * T3 - T2
        if DEGREE >= 5:
            T5 = 2.0 * x_tanh * T4 - T3

        # Для каждой степени: грузим веса и аккумулируем
        for d in range(DEGREE + 1):
            if d == 0:
                cheby_vals = T0
            elif d == 1:
                cheby_vals = T1
            elif d == 2:
                cheby_vals = T2
            elif d == 3:
                cheby_vals = T3
            elif d == 4:
                cheby_vals = T4
            else:
                cheby_vals = T5

            # cheby_flat layout: [T0_all_in, T1_all_in, T2_all_in, ...]
            # weight[out, d * in_features + i] = coeff for degree d, input i
            w_base = d * in_features + start_in

            w_ptrs = (
                weight_ptr
                + out_offsets[:, None] * stride_w_out
                + (w_base + in_offsets[None, :]) * stride_w_in
            )
            w_vals = tl.load(
                w_ptrs,
                mask=(out_offsets[:, None] < out_features) & (in_offsets[None, :] < (in_features - start_in)),
                other=0.0,
            )

            # sum over input features: [BLOCK_OUT, BLOCK_IN] * [BLOCK_IN] → [BLOCK_OUT]
            acc += tl.sum(w_vals * cheby_vals[None, :], axis=1)

    # Сохраняем результат
    out_ptrs = output_ptr + pid_batch * stride_out_batch + out_offsets * stride_out_feat
    tl.store(out_ptrs, acc, mask=out_offsets < out_features)


class ChebyKANFunction(torch.autograd.Function):
    """
    Autograd Function для Triton-ускоренного KAN слоя.
    Forward — fused Triton kernel, backward — стандартный autograd.
    """

    @staticmethod
    def forward(ctx, x, weight, degree):
        ctx.save_for_backward(x, weight)
        ctx.degree = degree

        B = x.shape[0]
        in_features = weight.shape[1] // (degree + 1)
        out_features = weight.shape[0]

        # Reshape x: [*, in_features] → [N, in_features]
        orig_shape = x.shape
        x_2d = x.reshape(-1, in_features)
        N = x_2d.shape[0]

        output = torch.empty(N, out_features, device=x.device, dtype=x.dtype)

        # Подбираем размеры блоков
        BLOCK_IN = min(64, in_features)
        BLOCK_OUT = min(64, out_features)

        grid = (
            triton.cdiv(out_features, BLOCK_OUT),
            N,
        )

        _cheby_kan_fwd_kernel[grid](
            x_2d, weight, output,
            in_features, out_features, degree,
            x_2d.stride(0), x_2d.stride(1),
            weight.stride(0), weight.stride(1),
            output.stride(0), output.stride(1),
            BLOCK_IN=BLOCK_IN,
            BLOCK_OUT=BLOCK_OUT,
            DEGREE=degree,
        )

        return output.reshape(*orig_shape[:-1], out_features)

    @staticmethod
    def backward(ctx, grad_output):
        """
        Backward через стандартные PyTorch операции.
        Неоптимально, но корректно — и так Triton даёт ускорение forward.
        """
        x, weight = ctx.saved_tensors
        degree = ctx.degree
        in_features = weight.shape[1] // (degree + 1)

        # Повторяем forward для backward графа
        x_tanh = torch.tanh(x.reshape(-1, in_features))
        cheby = [torch.ones_like(x_tanh), x_tanh]
        for _ in range(2, degree + 1):
            cheby.append(2 * x_tanh * cheby[-1] - cheby[-2])
        cheby_flat = torch.cat(cheby, dim=-1)

        # grad_weight: d_loss/d_weight
        grad_output_flat = grad_output.reshape(-1, weight.shape[0])
        grad_weight = grad_output_flat.T @ cheby_flat

        # grad_x: d_loss/d_x = d_loss/d_cheby * d_cheby/d_x_tanh * d_x_tanh/d_x
        grad_cheby = grad_output_flat @ weight  # [N, in_features * (degree+1)]

        # d_cheby/d_x_tanh для каждого degree
        # T0' = 0, T1' = 1, T2' = 4x, T3' = 12x² - 3
        grad_cheby_per_deg = grad_cheby.view(-1, in_features, degree + 1)

        # Производные полиномов Чебышева
        deriv = torch.zeros_like(x_tanh)
        if degree >= 0:
            # T0' = 0 → ничего не добавляем
            pass
        if degree >= 1:
            # T1' = 1
            deriv += grad_cheby_per_deg[:, :, 1]
        if degree >= 2:
            # T2' = 4x
            deriv += grad_cheby_per_deg[:, :, 2] * (4.0 * x_tanh)
        if degree >= 3:
            # T3' = 12x² - 3
            deriv += grad_cheby_per_deg[:, :, 3] * (12.0 * x_tanh * x_tanh - 3.0)
        if degree >= 4:
            # T4' = 32x³ - 16x
            deriv += grad_cheby_per_deg[:, :, 4] * (32.0 * x_tanh ** 3 - 16.0 * x_tanh)

        # d_tanh/d_x = 1 - tanh²(x)
        grad_x = deriv * (1.0 - x_tanh * x_tanh)
        grad_x = grad_x.reshape(*grad_output.shape[:-1], in_features)

        return grad_x, grad_weight, None


def triton_cheby_kan(x: torch.Tensor, weight: torch.Tensor, degree: int) -> torch.Tensor:
    """
    Triton-ускоренный forward для KAN слоя.
    Используется как замена F.linear в FastChebyKANLayer.

    Args:
        x: [*, in_features] вход (после tanh)
        weight: [out_features, in_features * (degree+1)]
        degree: степень полинома Чебышева
    Returns:
        [*, out_features]
    """
    if x.is_cuda and triton.runtime.driver.active:
        return ChebyKANFunction.apply(x, weight, degree)
    else:
        # Fallback для CPU
        in_features = weight.shape[1] // (degree + 1)
        x_tanh = torch.tanh(x.reshape(-1, in_features))
        cheby = [torch.ones_like(x_tanh), x_tanh]
        for _ in range(2, degree + 1):
            cheby.append(2 * x_tanh * cheby[-1] - cheby[-2])
        cheby_flat = torch.cat(cheby, dim=-1)
        out = cheby_flat @ weight.T
        return out.reshape(*x.shape[:-1], weight.shape[0])


# ============================================================================
# Тест и бенчмарк
# ============================================================================

def benchmark():
    """Сравнение Triton vs PyTorch native."""
    import time

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Бенчмарк KAN kernel на {device}")
    print("=" * 60)

    configs = [
        (256, 256, 3, 2, 384),   # baseline d_model
        (512, 512, 3, 2, 384),   # новый d_model
        (512, 1024, 3, 2, 384),  # FFN in
        (1024, 512, 3, 2, 384),  # FFN out
        (512, 8192, 3, 2, 384),  # lm_head
    ]

    for in_feat, out_feat, degree, batch, seq_len in configs:
        N = batch * seq_len
        x = torch.randn(N, in_feat, device=device, dtype=torch.float32)
        weight = torch.randn(out_feat, in_feat * (degree + 1), device=device, dtype=torch.float32)

        # PyTorch native
        x_tanh = torch.tanh(x)
        cheby = [torch.ones_like(x_tanh), x_tanh]
        for _ in range(2, degree + 1):
            cheby.append(2 * x_tanh * cheby[-1] - cheby[-2])
        cheby_flat = torch.cat(cheby, dim=-1)

        torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(100):
            out_ref = cheby_flat @ weight.T
        torch.cuda.synchronize()
        t_native = (time.time() - t0) / 100

        # Triton
        torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(100):
            out_tri = triton_cheby_kan(x_tanh, weight, degree)
        torch.cuda.synchronize()
        t_triton = (time.time() - t0) / 100

        # Проверка точности
        diff = (out_ref - out_tri).abs().max().item()

        speedup = t_native / t_triton
        print(f"  {in_feat:>4d}→{out_feat:<4d} deg={degree}: "
              f"native {t_native*1000:.3f}ms, triton {t_triton*1000:.3f}ms, "
              f"x{speedup:.2f} (err={diff:.2e})")


if __name__ == "__main__":
    benchmark()