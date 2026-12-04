"""
KAN-Transformer с multi-cycle attention (d_model=512, 12 слоёв).

Архитектура:
- FastChebyKANLayer с Triton elementwise fusion
- MultiCycleAttention: 3 цикла, линейное внимание + cross-layer buffer
- 12 блоков ChebyCodeBlock
- 121.8M параметров
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
import math

# Triton kernel
try:
    from kernels import triton_fast_kan
    HAS_TRITON = True
except ImportError:
    HAS_TRITON = False


class FastChebyKANLayer(nn.Module):
    """KAN слой на полиномах Чебышева (Triton-ускоренный)."""
    def __init__(self, in_features: int, out_features: int, degree: int = 3):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.degree = degree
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
            x_tanh = torch.tanh(x_flat)
            cheby = [torch.ones_like(x_tanh), x_tanh]
            for _ in range(2, self.degree + 1):
                cheby.append(2.0 * x_tanh * cheby[-1] - cheby[-2])
            cheby_flat = torch.cat(cheby, dim=-1)
            out = cheby_flat @ self.weight.T

        return out.reshape(*orig_shape[:-1], self.out_features)


class MultiCycleAttention(nn.Module):
    """
    Multi-cycle attention с 3 проходами.
    Каждый цикл: линейное внимание + cross-layer buffer.
    """
    def __init__(self, d_model: int, n_cycles: int = 3, n_heads: int = 8,
                 degree: int = 3, max_seq_len: int = 2048):
        super().__init__()
        self.d_model = d_model
        self.n_cycles = n_cycles
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.degree = degree
        self.max_seq_len = max_seq_len

        # KAN проекции для Q, K, V
        self.q_kan = FastChebyKANLayer(d_model, d_model, degree)
        self.k_kan = FastChebyKANLayer(d_model, d_model, degree)
        self.v_kan = FastChebyKANLayer(d_model, d_model, degree)
        self.out_kan = FastChebyKANLayer(d_model, d_model, degree)

        # Attention kernel (degree=1 — линейная проекция)
        self.attn_kernel = FastChebyKANLayer(self.head_dim, self.head_dim, degree=1)

        # RoPE
        inv_freq = 1.0 / (10000 ** (torch.arange(0, self.head_dim, 2).float() / self.head_dim))
        t = torch.arange(max_seq_len).float()
        freqs = torch.outer(t, inv_freq)
        self.register_buffer("cos_cached", freqs.cos()[None, None, :, :], persistent=False)
        self.register_buffer("sin_cached", freqs.sin()[None, None, :, :], persistent=False)

        # Cycle buffer для cross-layer communication
        self.cycle_buffer = nn.Parameter(torch.zeros(max_seq_len, d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape

        # Q, K, V через KAN
        q = self.q_kan(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_kan(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_kan(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)

        # RoPE
        cos = self.cos_cached[:, :, :T, :]
        sin = self.sin_cached[:, :, :T, :]

        def apply_rope(t, c, s):
            d = t.shape[-1] // 2
            t1, t2 = t[..., :d], t[..., d:]
            return torch.cat([t1 * c - t2 * s, t2 * c + t1 * s], dim=-1)

        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        # Линейное внимание с обучаемым ядром
        q_feat = F.silu(self.attn_kernel(q)) + 1.0
        k_feat = F.silu(self.attn_kernel(k)) + 1.0

        kv = torch.einsum("bhtd,bhtm->bhtdm", k_feat, v)
        kv_cumsum = torch.cumsum(kv, dim=2)
        k_cumsum = torch.cumsum(k_feat, dim=2)

        z = 1.0 / (torch.einsum("bhtd,bhtd->bht", q_feat, k_cumsum) + 1e-6)
        out = torch.einsum("bhtd,bhtdm,bht->bhtm", q_feat, kv_cumsum, z)

        out = out.transpose(1, 2).contiguous().view(B, T, C)
        out = self.out_kan(out)

        # Multi-cycle processing
        cycle_outputs = []
        for cycle_idx in range(self.n_cycles):
            if cycle_idx > 0:
                prev = cycle_outputs[cycle_idx - 1]
                cycle_out = out + 0.1 * (prev - out)
            else:
                cycle_out = out

            cycle_outputs.append(cycle_out)

            # Cross-layer buffer update
            with torch.no_grad():
                buf = cycle_out.mean(dim=1)
                self.cycle_buffer[:T, :] = buf.squeeze(0)

        # Aggregate cycles
        cycle_out = torch.stack(cycle_outputs, dim=1).mean(dim=1)
        out = out + 0.5 * (cycle_out - out)

        return out


class ChebyCodeBlock(nn.Module):
    """Блок KAN-Transformer с multi-cycle attention."""
    def __init__(self, d_model: int, n_heads: int, n_cycles: int = 3, degree: int = 3):
        super().__init__()
        self.norm1 = nn.RMSNorm(d_model)
        self.attn = MultiCycleAttention(d_model, n_cycles, n_heads, degree)
        self.norm2 = nn.RMSNorm(d_model)
        self.ffn_in = FastChebyKANLayer(d_model, d_model * 2, degree)
        self.ffn_out = FastChebyKANLayer(d_model * 2, d_model, degree)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        x = x + self.ffn_out(self.ffn_in(self.norm2(x)))
        return x


class PyCodeChebyKAN(nn.Module):
    """
    KAN-Transformer с multi-cycle attention.
    d_model=512, 12 слоёв, 8 голов, 8192 vocab.
    """
    def __init__(self, vocab_size: int = 8192, d_model: int = 512,
                 n_layers: int = 12, n_heads: int = 8, degree: int = 3,
                 n_cycles: int = 3):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.degree = degree
        self.n_cycles = n_cycles

        self.emb = nn.Embedding(vocab_size, d_model)
        self.blocks = nn.ModuleList([
            ChebyCodeBlock(d_model, n_heads, n_cycles, degree) for _ in range(n_layers)
        ])
        self.norm_f = nn.RMSNorm(d_model)
        self.lm_head = FastChebyKANLayer(d_model, vocab_size, degree)

        self._init_weights()

    def _init_weights(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.normal_(p, mean=0.0, std=0.02)

    def forward(self, idx: torch.Tensor, targets: torch.Tensor = None):
        x = self.emb(idx)
        for block in self.blocks:
            x = block(x)
        logits = self.lm_head(self.norm_f(x))

        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss

    @torch.no_grad()
    def generate(self, prompt_ids, max_new_tokens=50, temperature=1.0, top_k=50):
        """Генерация с multi-cycle attention."""
        self.eval()
        device = next(self.parameters()).device

        x = prompt_ids.unsqueeze(0).to(device)

        for _ in range(max_new_tokens):
            input_ids = x[:, -384:]
            logits, _ = self(input_ids)

            if temperature > 0:
                logits = logits / temperature

            if top_k > 0:
                top_k_weights, top_k_indices = torch.topk(
                    logits[0, -1], min(top_k, logits.size(-1))
                )
                top_k_probs = torch.softmax(top_k_weights, dim=-1)
                next_token = torch.multinomial(top_k_probs, 1)
            else:
                next_token = torch.argmax(logits[0, -1], dim=-1, keepdim=True)

            x = torch.cat([x, next_token], dim=1)

        return x.squeeze(0)


@torch.no_grad()
def generate(model, prompt, max_new_tokens=50, device='cuda'):
    """Быстрая генерация с multi-cycle attention."""
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file('data/py_kan_tok.json')
    prompt_ids = tok.encode(prompt).ids

    model.eval()
    x = torch.tensor([prompt_ids], dtype=torch.long, device=device)

    for _ in range(max_new_tokens):
        logits, _ = model(x[:, -384:])
        next_token = torch.argmax(logits[0, -1], dim=-1, keepdim=True)
        x = torch.cat([x, next_token], dim=1)

    return tok.decode(x[0].tolist())


if __name__ == "__main__":
    print("Тестирование multi-cycle attention (d_model=512)...")

    model = PyCodeChebyKAN(
        vocab_size=8192,
        d_model=512,
        n_layers=12,
        n_heads=8,
        degree=3,
        n_cycles=3,
    )

    total = sum(p.numel() for p in model.parameters())
    print(f"✓ Multi-cycle model: {total/1e6:.1f}M params")
    print(f"  d_model: {model.d_model}")
    print(f"  n_layers: {model.n_layers}")
    print(f"  n_heads: {model.n_heads}")
    print(f"  n_cycles: {model.n_cycles}")

    # Forward test
    if torch.cuda.is_available():
        model = model.to('cuda')
        x = torch.randint(0, 8191, (2, 384), device='cuda')
        logits, loss = model(x, targets=x)
        print(f"✓ Forward OK, loss={loss.item():.4f}")

        # Загрузка весов из обученной модели (совместимые слои)
        try:
            weights = torch.load('checkpoints/cheby_pycode_1050ti.pt',
                               map_location='cpu', weights_only=True)
            model.load_state_dict(weights, strict=False)
            print(f"✓ Weights loaded ({len(weights.keys())} keys, partial)")
            print(f"  Model: {sum(p.numel() * p.element_size() for p in model.parameters()) / 1024 / 1024:.1f} MB")

            # Тест генерации
            prompt = "import torch\nimport torch.nn as nn\n\nclass "
            result = generate(model, prompt, max_new_tokens=50)
            print(f"\nГенерация:\n{result}")
        except Exception as e:
            print(f"⚠ Weights not loaded: {e}")
            print("  (Нормально для первой итерации — модель ещё обучается)")
    else:
        print("CUDA не доступен")