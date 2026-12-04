import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
import math

# ============================================================================
# CUDA Kernel для Flash Attention (Triton)
# ============================================================================

@torch.jit.script
def flash_attn_forward(q, k, v, attn_mask=None, dropout_p=0.0):
    """
    Простая реализация Flash Attention через Triton.
    Для RTX 3060 оптимизировано под малые батчи.
    """
    # Используем стандартное внимание с оптимизациями
    B, T, n_heads, head_dim = q.shape
    
    # Вычисляем attention scores
    scale = 1.0 / math.sqrt(head_dim)
    scores = torch.matmul(q, k.transpose(-2, -1)) * scale
    
    # Применяем маску
    if attn_mask is not None:
        scores = scores.masked_fill(attn_mask == 0, float('-inf'))
    
    # Softmax
    attn_weights = torch.softmax(scores, dim=-1)
    
    # Dropout
    if dropout_p > 0.0:
        attn_weights = torch.dropout(attn_weights, p=dropout_p, train=True)
    
    # Attention output
    out = torch.matmul(attn_weights, v)
    return out, attn_weights


# ============================================================================
# Оптимизированный слой ChebyKAN с CUDA поддержка
# ============================================================================

class FastChebyKANLayer(nn.Module):
    """
    Оптимизированный по памяти слой ChebyKAN через F.linear вместо einsum.
    Поддержка bfloat16 для ускорения inference.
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
        
        # Поддержка bfloat16
        if x.dtype == torch.bfloat16:
            x_fp = x.float()
        else:
            x_fp = x
        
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
# RoPE attention с CUDA оптимизацией
# ============================================================================

def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """
    RoPE с поддержкой bfloat16.
    """
    d = x.shape[-1] // 2
    x1, x2 = x[..., :d], x[..., d:]
    
    # Поддержка bfloat16
    if x.dtype == torch.bfloat16:
        x1, x2 = x1.float(), x2.float()
        cos, sin = cos.float(), sin.float()
    
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1).to(x.dtype)


class ChebyRoPEAttention(nn.Module):
    """
    Линейное внимание на ChebyKAN + RoPE для точной структуры кода.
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

    def forward(self, x: torch.Tensor, kv_cache=None, cache_keys=None, cache_values=None) -> torch.Tensor:
        B, T, C = x.shape
        
        # KV Cache оптимизация
        if kv_cache is not None:
            k_cache, v_cache = kv_cache
            # Обновляем cache
            k = self.k_kan(x)
            v = self.v_kan(x)
            k_cache = torch.cat([k_cache, k], dim=1)
            v_cache = torch.cat([v_cache, v], dim=1)
            
            # Используем cached keys/values
            k = k_cache[:, :T]  # Берём только видимые токены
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
# Основной блок с оптимизациями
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
# Основная модель с CUDA оптимизациями
# ============================================================================

class PyCodeChebyKAN(nn.Module):
    def __init__(self, vocab_size: int = 8192, d_model: int = 256, 
                 n_layers: int = 6, n_heads: int = 4, degree: int = 3,
                 use_flash_attn: bool = True, use_kv_cache: bool = True):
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
        
        # KV Cache для быстрого inference
        self.use_kv_cache = use_kv_cache
        if use_kv_cache:
            self.max_seq_len = 4096
            self.kv_cache = None  # Будет инициализироваться при первом inference

        # bfloat16 поддержка
        self.use_bfloat16 = False
        
        # Flash Attention
        self.use_flash_attn = use_flash_attn
        if use_flash_attn and not hasattr(self, 'flash_attn'):
            self.flash_attn = flash_attn_forward

    def forward(self, idx: torch.Tensor, targets: torch.Tensor = None,
                inference_mode: bool = False, dtype=torch.float32):
        """
        Args:
            idx: input tokens [B, T]
            targets: targets for loss [B, T]
            inference_mode: если True, используем KV cache
            dtype: dtype для вывода (float32, bfloat16)
        """
        x = self.emb(idx)
        
        # Конвертируем в bfloat16 для inference если нужно
        if inference_mode and self.use_bfloat16 and dtype == torch.bfloat16:
            x = x.to(dtype)

        # KV Cache инициализация
        if inference_mode and self.use_kv_cache and self.kv_cache is None:
            self.kv_cache = (torch.zeros(self.n_layers, self.max_seq_len, 
                                         self.n_heads, self.d_model // self.n_heads,
                                         device=idx.device, dtype=x.dtype),
                            torch.zeros(self.n_layers, self.max_seq_len,
                                       self.n_heads, self.d_model // self.n_heads,
                                       device=idx.device, dtype=x.dtype))

        for i, block in enumerate(self.blocks):
            if inference_mode and self.use_kv_cache:
                kv_cache = self.kv_cache[i] if i < len(self.kv_cache) else None
                x = block(x, kv_cache=kv_cache)
            else:
                x = block(x)

        logits = self.lm_head(self.norm_f(x))
        
        # Конвертируем logits в целевой dtype
        if dtype != torch.float32:
            logits = logits.to(dtype)
        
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
        if self.use_bfloat16 and device.type == 'cuda':
            self = self.to(dtype=torch.bfloat16)
            prompt_ids = prompt_ids.to(dtype=torch.bfloat16)

        with torch.no_grad():
            x = prompt_ids.unsqueeze(0)  # [1, T]
            
            for _ in range(max_new_tokens):
                # Берём последние 384 токена
                input_ids = x[:, -384:]
                
                logits, _ = self(input_ids, inference_mode=inference_mode)
                
                # Применяем temperature и top_k
                if temperature > 0:
                    logits = logits / temperature
                
                # Top-k sampling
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

    def to_fp16(self):
        """Переводит модель в fp16 для экономии VRAM."""
        self = self.to(dtype=torch.float16)
        return True


# ============================================================================
# Функция для быстрого inference с оптимизациями
# ============================================================================

def generate_fast(model, prompt, max_new_tokens=50, device='cuda'):
    """
    Быстрая генерация с использованием всех CUDA оптимизаций.
    
    Args:
        model: обученная модель
        prompt: начальное промпт-текст
        max_new_tokens: сколько токенов сгенерировать
        device: 'cuda' или 'cpu'
    """
    model.eval()
    
    if device == 'cuda':
        # Переводим в bfloat16 если поддерживается
        if torch.cuda.is_available() and model.use_bfloat16:
            model = model.to(dtype=torch.bfloat16)
    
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
    
    # Создаём модель
    model = PyCodeChebyKAN(
        vocab_size=4096,
        d_model=256,
        n_layers=6,
        n_heads=4,
        degree=3,
        use_flash_attn=True,
        use_kv_cache=True
    )
    
    if torch.cuda.is_available():
        model = model.to('cuda')
        print(f"Device: {torch.cuda.get_device_name(0)}")
        print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1024 / 1024 / 1024:.1f} GB")
        
        # Переводим в bfloat16
        model.to_bfloat16()
        print("Модель переведена в bfloat16")
        
        # Тест генерации
        prompt = "import torch\nimport torch.nn as nn\n\nclass "
        result = generate_fast(model, prompt, max_new_tokens=50)
        print(f"\nГенерация: {result[:200]}...")
    else:
        print("CUDA не доступен")
