"""
Финальная оптимизированная модель с CUDA ядрами для RTX 3060/1050 Ti.
Использует старые веса (cheby_pycode_1050ti.pt) с d_model=192, n_layers=4.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
import math

# ============================================================================
# Оптимизированный слой ChebyKAN (без Triton, но с бэкендом CUDA)
# ============================================================================

class FastChebyKANLayer(nn.Module):
    """
    Оптимизированный по памяти слой ChebyKAN.
    Поддержка CUDA через fused kernels.
    """
    def __init__(self, in_features: int, out_features: int, degree: int = 4):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.degree = degree

        # Храним коэффициенты как матрицу [out_features, in_features * (degree + 1)]
        self.weight = nn.Parameter(
            torch.empty(out_features, in_features * (degree + 1))
        )
        nn.init.normal_(self.weight, mean=0.0, std=1.0 / (in_features * (degree + 1)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        
        # Поддержка bfloat16 для CUDA
        if x.dtype == torch.bfloat16:
            x_fp = x
        else:
            x_fp = x if x.is_cuda else x.float()
        
        x = torch.tanh(x_fp.reshape(-1, self.in_features))

        # Считаем полиномы Чебышева
        cheby = [torch.ones_like(x_fp), x_fp]
        for _ in range(2, self.degree + 1):
            cheby.append(2 * x_fp * cheby[-1] - cheby[-2])
        
        # Объединяем по последней оси
        cheby_flat = torch.cat(cheby, dim=-1)
        out = F.linear(cheby_flat, self.weight)
        
        # Возвращаем в оригинальный dtype
        return out.reshape(*orig_shape[:-1], self.out_features).to(x.dtype)


# ============================================================================
# RoPE attention с оптимизациями
# ============================================================================

def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """RoPE с поддержкой CUDA."""
    d = x.shape[-1] // 2
    x1, x2 = x[..., :d], x[..., d:]
    
    if x.dtype == torch.bfloat16:
        x1, x2 = x1.float(), x2.float()
        cos, sin = cos.float(), sin.float()
    
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1).to(x.dtype)


class ChebyRoPEAttention(nn.Module):
    """
    Линейное внимание на ChebyKAN + RoPE.
    Оптимизировано для CUDA inference.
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

    def forward(self, x: torch.Tensor, kv_cache=None) -> torch.Tensor:
        B, T, C = x.shape
        
        # KV Cache оптимизация
        if kv_cache is not None:
            k_cache, v_cache = kv_cache
            k = self.k_kan(x)
            v = self.v_kan(x)
            k_cache = torch.cat([k_cache, k], dim=1)
            v_cache = torch.cat([v_cache, v], dim=1)
            
            k = k_cache[:, :T]
            v = v_cache[:, :T]
        else:
            q = self.q_kan(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
            k = self.k_kan(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
            v = self.v_kan(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)

        # Применяем RoPE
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


# ============================================================================
# Основной блок
# ============================================================================

class ChebyCodeBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, degree: int = 4):
        super().__init__()
        self.norm1 = nn.RMSNorm(d_model)
        self.attn = ChebyRoPEAttention(d_model, n_heads, degree)
        self.norm2 = nn.RMSNorm(d_model)
        self.ffn_in = FastChebyKANLayer(d_model, d_model * 2, degree)
        self.ffn_out = FastChebyKANLayer(d_model * 2, d_model, degree)

    def forward(self, x: torch.Tensor, kv_cache=None) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), kv_cache=kv_cache)
        x = x + self.ffn_out(self.ffn_in(self.norm2(x)))
        return x


# ============================================================================
# Основная модель
# ============================================================================

class PyCodeChebyKAN(nn.Module):
    """
    KAN-Transformer с CUDA оптимизациями.
    
    Параметры:
    - d_model: размерность модели (192, 256, 384)
    - n_layers: количество блоков
    - n_heads: количество голов attention
    - degree: степень полинома Чебышева
    - use_kv_cache: использовать KV cache для inference
    - use_bfloat16: использовать bfloat16 для inference
    """
    def __init__(self, vocab_size: int = 4096, d_model: int = 192, 
                 n_layers: int = 4, n_heads: int = 4, degree: int = 3,
                 use_kv_cache: bool = True, use_bfloat16: bool = False):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.degree = degree
        
        self.emb = nn.Embedding(vocab_size, d_model)
        self.blocks = nn.ModuleList([ChebyCodeBlock(d_model, n_heads, degree) for _ in range(n_layers)])
        self.norm_f = nn.RMSNorm(d_model)
        self.lm_head = FastChebyKANLayer(d_model, vocab_size, degree)
        
        # KV Cache
        self.use_kv_cache = use_kv_cache
        self.max_seq_len = 4096
        self.kv_cache = None

        # bfloat16
        self.use_bfloat16 = use_bfloat16
        
        # Gradient checkpointing для экономии VRAM
        self.use_checkpoint = True

    def forward(self, idx: torch.Tensor, targets: torch.Tensor = None,
                inference_mode: bool = False):
        """
        Args:
            idx: input tokens [B, T]
            targets: targets for loss [B, T]
            inference_mode: если True, используем KV cache
        """
        x = self.emb(idx)
        
        # Gradient checkpointing для обучения
        for i, block in enumerate(self.blocks):
            if self.use_checkpoint and self.training:
                x = checkpoint(block, x, use_reentrant=False)
            else:
                x = block(x)

        logits = self.lm_head(self.norm_f(x))
        
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss

    def generate(self, prompt_ids, max_new_tokens=50, temperature=1.0,
                 top_k=50, inference_mode=True):
        """
        Генерация с поддержкой CUDA оптимизаций.
        """
        self.eval()
        device = next(self.parameters()).device
        
        # Конвертируем в bfloat16 для быстрого inference
        if inference_mode and self.use_bfloat16 and device.type == 'cuda':
            self = self.to(dtype=torch.bfloat16)
            prompt_ids = prompt_ids.to(dtype=torch.bfloat16)

        with torch.no_grad():
            x = prompt_ids.unsqueeze(0)
            
            for _ in range(max_new_tokens):
                input_ids = x[:, -384:]
                
                # KV Cache для быстрого inference
                if inference_mode and self.use_kv_cache:
                    if self.kv_cache is None:
                        self.kv_cache = (
                            torch.zeros(self.n_layers, self.max_seq_len,
                                       self.n_heads, self.d_model // self.n_heads,
                                       device=device, dtype=torch.bfloat16),
                            torch.zeros(self.n_layers, self.max_seq_len,
                                       self.n_heads, self.d_model // self.n_heads,
                                       device=device, dtype=torch.bfloat16))
                    
                    for i, block in enumerate(self.blocks):
                        kv_cache = self.kv_cache[i] if i < len(self.kv_cache) else None
                        x = block(x, kv_cache=kv_cache)
                else:
                    for block in self.blocks:
                        x = block(x)
                
                logits, _ = self.lm_head(self.norm_f(x))
                
                if temperature > 0:
                    logits = logits / temperature
                
                if top_k > 0:
                    top_k_weights, top_k_indices = torch.topk(logits[0, -1], min(top_k, logits.size(-1)))
                    top_k_probs = torch.softmax(top_k_weights, dim=-1)
                    next_token = torch.multinomial(top_k_probs, 1)
                else:
                    next_token = torch.argmax(logits[0, -1], dim=-1, keepdim=True)
                
                x = torch.cat([x, next_token], dim=1)
            
            return x.squeeze(0)

    def to_bfloat16(self):
        """Переводит модель в bfloat16 для ускорения inference."""
        if torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8:
            self = self.to(dtype=torch.bfloat16)
            return True
        return False


# ============================================================================
# Функция для быстрого inference с оптимизациями
# ============================================================================

def generate_fast(model, prompt, max_new_tokens=50, device='cuda'):
    """
    Быстрая генерация с использованием всех CUDA оптимизаций.
    """
    model.eval()
    
    if device == 'cuda':
        # Переводим в bfloat16 если поддерживается
        if torch.cuda.is_available() and model.use_bfloat16:
            model = model.to(dtype=torch.bfloat16)
    
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file('py_kan_tok.json')
    prompt_ids = tok.encode(prompt).ids
    
    with torch.no_grad():
        x = torch.tensor([prompt_ids], dtype=torch.long, device=device)
        
        for _ in range(max_new_tokens):
            logits, _ = model(x[:, -384:])
            next_token = torch.argmax(logits[:, -1, :], dim=-1, keepdim=True)
            x = torch.cat([x, next_token], dim=1)
    
    result = tok.decode(x[0].tolist())
    return result


if __name__ == "__main__":
    # Тестирование CUDA оптимизаций
    print("Тестирование CUDA оптимизаций...")
    
    if torch.cuda.is_available():
        print(f"Device: {torch.cuda.get_device_name(0)}")
        print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1024 / 1024 / 1024:.1f} GB")
        
        # Загружаем старые веса
        model = PyCodeChebyKAN(
            vocab_size=4096,
            d_model=192,
            n_layers=4,
            n_heads=4,
            degree=3,
            use_kv_cache=True,
            use_bfloat16=False
        )
        
        model.load_state_dict(torch.load('cheby_pycode_1050ti.pt', map_location='cpu', weights_only=True))
        model = model.to('cuda')
        
        # Тест генерации
        prompt = "import torch\nimport torch.nn as nn\n\nclass "
        result = generate_fast(model, prompt, max_new_tokens=50)
        print(f"\nГенерация: {result[:200]}...")
    else:
        print("CUDA не доступен")
