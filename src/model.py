import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
import math

# Triton elementwise fusion для KAN слоёв
try:
    from kernels import triton_fast_kan
    HAS_TRITON = True
except ImportError:
    HAS_TRITON = False


class FastChebyKANLayer(nn.Module):
    """
    KAN слой на полиномах Чебышева.
    
    С Triton: fused tanh + Chebyshev (elementwise) + cuBLAS matmul.
    Без Triton: стандартный PyTorch.
    """
    def __init__(self, in_features: int, out_features: int, degree: int = 3):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.degree = degree

        # Веса: [out_features, in_features * (degree + 1)]
        self.weight = nn.Parameter(
            torch.empty(out_features, in_features * (degree + 1))
        )
        nn.init.normal_(self.weight, mean=0.0, std=1.0 / (in_features * (degree + 1)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        x_flat = x.reshape(-1, self.in_features)

        if HAS_TRITON and x.is_cuda:
            out = triton_fast_kan(x_flat, self.weight, self.degree)
        else:
            # Стандартный путь (CPU или нет Triton)
            x_tanh = torch.tanh(x_flat)
            cheby = [torch.ones_like(x_tanh), x_tanh]
            for _ in range(2, self.degree + 1):
                cheby.append(2.0 * x_tanh * cheby[-1] - cheby[-2])
            cheby_flat = torch.cat(cheby, dim=-1)
            out = cheby_flat @ self.weight.T

        return out.reshape(*orig_shape[:-1], self.out_features)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: [B, H, T, D]
    d = x.shape[-1] // 2
    x1, x2 = x[..., :d], x[..., d:]
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)


class ChebyRoPEAttention(nn.Module):
    """
    Линейное внимание на ChebyKAN + позиционное кодирование RoPE для точной структуры кода.
    """
    def __init__(self, d_model: int, n_heads: int, degree: int = 4, max_seq_len: int = 2048):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads

        self.q_kan = FastChebyKANLayer(d_model, d_model, degree)
        self.k_kan = FastChebyKANLayer(d_model, d_model, degree)
        self.v_kan = FastChebyKANLayer(d_model, d_model, degree)
        self.out_kan = FastChebyKANLayer(d_model, d_model, degree)
        self.kernel_kan = FastChebyKANLayer(self.head_dim, self.head_dim, degree)

        # Предрасчет частот для RoPE
        inv_freq = 1.0 / (10000 ** (torch.arange(0, self.head_dim, 2).float() / self.head_dim))
        t = torch.arange(max_seq_len).float()
        freqs = torch.outer(t, inv_freq)
        self.register_buffer("cos_cached", freqs.cos()[None, None, :, :], persistent=False)
        self.register_buffer("sin_cached", freqs.sin()[None, None, :, :], persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        q = self.q_kan(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_kan(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_kan(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)

        # Применяем RoPE до полиномиального ядра
        cos = self.cos_cached[:, :, :T, :]
        sin = self.sin_cached[:, :, :T, :]
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        # Замена Softmax на обучаемое положительное полиномиальное ядро
        q_feat = F.silu(self.kernel_kan(q)) + 1.0
        k_feat = F.silu(self.kernel_kan(k)) + 1.0

        # Каузальное линейное внимание
        kv = torch.einsum("bhtd,bhtm->bhtdm", k_feat, v)
        kv_cumsum = torch.cumsum(kv, dim=2)
        k_cumsum = torch.cumsum(k_feat, dim=2)
        
        z = 1.0 / (torch.einsum("bhtd,bhtd->bht", q_feat, k_cumsum) + 1e-6)
        out = torch.einsum("bhtd,bhtdm,bht->bhtm", q_feat, kv_cumsum, z)
        
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        return self.out_kan(out)


class ChebyCodeBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, degree: int = 4):
        super().__init__()
        self.norm1 = nn.RMSNorm(d_model)
        self.attn = ChebyRoPEAttention(d_model, n_heads, degree)
        self.norm2 = nn.RMSNorm(d_model)
        self.ffn_in = FastChebyKANLayer(d_model, d_model * 2, degree)
        self.ffn_out = FastChebyKANLayer(d_model * 2, d_model, degree)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        x = x + self.ffn_out(self.ffn_in(self.norm2(x)))
        return x


class PyCodeChebyKAN(nn.Module):
    def __init__(self, vocab_size: int = 8192, d_model: int = 512, n_layers: int = 12, n_heads: int = 8, degree: int = 3, use_compile: bool = True):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, d_model)
        self.blocks = nn.ModuleList([ChebyCodeBlock(d_model, n_heads, degree) for _ in range(n_layers)])
        self.norm_f = nn.RMSNorm(d_model)
        self.lm_head = FastChebyKANLayer(d_model, vocab_size, degree)
        self.use_checkpoint = True  # Экономит до 50% VRAM

        # torch.compile — max-autotune без CUDAGraphs (не конфликтует с grad accum)
        self._compiled = False
        if use_compile and torch.cuda.is_available():
            try:
                self.forward = torch.compile(
                    self.forward,
                    mode="max-autotune-no-cudagraphs",
                )
                self._compiled = True
                print(f"  [PyCodeChebyKAN] torch.compile включён (mode=max-autotune-no-cudagraphs)")
            except Exception as e:
                print(f"  [PyCodeChebyKAN] torch.compile недоступен: {e}")

    def forward(self, idx: torch.Tensor, targets: torch.Tensor = None):
        x = self.emb(idx)
        for block in self.blocks:
            if self.use_checkpoint and self.training and not self._compiled:
                x = checkpoint(block, x, use_reentrant=False)
            else:
                x = block(x)
        logits = self.lm_head(self.norm_f(x))

        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss
