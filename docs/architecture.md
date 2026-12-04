# Архитектура модели

## 📐 Общая схема

```
                    ┌─────────────────────────────────┐
                    │        PyCodeChebyKAN            │
                    ├─────────────────────────────────┤
 Input Tokens ──→  │  Embedding (vocab=4096, d=256)  │
                    │         ↓                       │
                    │  ┌─────────────────────────┐    │
                    │  │  Block 1 (6 layers)     │    │
                    │  │  ┌───────────────────┐  │    │
                    │  │  │ MultiCycleAttn     │  │    │
                    │  │  │  Cycle 1: Attn    │  │    │
                    │  │  │  Cycle 2: Attn    │  │    │
                    │  │  │  Cycle 3: Attn    │  │    │
                    │  │  │  + Residual       │  │    │
                    │  │  └───────────────────┘  │    │
                    │  │         ↓               │    │
                    │  │  ┌───────────────────┐  │    │
                    │  │  │ FFN (ChebyKAN)    │  │    │
                    │  │  │  d→2d→d           │  │    │
                    │  │  │  + Residual       │  │    │
                    │  │  └───────────────────┘  │    │
                    │  └─────────────────────────┘    │
                    │         ↓ (×6)                  │
                    │  RMSNorm                        │
                    │         ↓                       │
                    │  LM Head (ChebyKAN d→vocab)     │
                    │         ↓                       │
                    │  Logits [B, T, vocab]           │
                    └─────────────────────────────────┘
```

---

## 🧩 Компоненты

### 1. FastChebyKANLayer

```python
class FastChebyKANLayer(nn.Module):
    """
    Слой с полиномами Чебышева.
    
    Математика:
        y = Σ_{i=0}^{degree} w_i · T_i(x)
        
        где:
        T_0(x) = 1           (identity)
        T_1(x) = x           (linear)
        T_i(x) = 2x·T_{i-1}(x) - T_{i-2}(x)   (рекуррентно)
    """
```

**Параметры:**
- `in_features`: размер входа
- `out_features`: размер выхода
- `degree`: степень полинома (3-4)

**Память:** `out_features × in_features × (degree + 1)` параметров

### 2. Multi-Cycle Attention

```python
class MultiCycleAttention(nn.Module):
    """
    Multi-cycle внимание с несколькими проходами.
    
    Процесс:
        1. KAN трансформация для q, k, v
        2. RoPE позиционное кодирование
        3. Линейное внимание через полиномиальное ядро
        4. n_cycles итераций с cross-layer communication
        5. Aggregate и fused residual
    """
```

**Циклы:**
```
Cycle 1: Attention → output_1
Cycle 2: output_1 + 0.1*(output_1 - output_0) → output_2
Cycle 3: output_2 + 0.1*(output_2 - output_1) → output_3

Final: mean(cycle_outputs) + 0.5*residual
```

### 3. RoPE (Rotary Position Embedding)

```python
def apply_rope(x, cos, sin):
    """
    Позиционное кодирование через вращение.
    
    Математика:
        RoPE(x, pos) = x · cos(pos) + rotate(x) · sin(pos)
    """
```

### 4. ChebyCodeBlock

```python
class ChebyCodeBlock(nn.Module):
    """
    Блок трансформера с KAN.
    
    Структура:
        x = x + MultiCycleAttention(Norm1(x))
        x = x + FFN_out(FFN_in(Norm2(x)))
    """
```

---

## 📊 Размерности

| Компонент | Вход | Выход | Параметры |
|-----------|------|-------|-----------|
| Embedding | 4096 | 256 | 1,048,576 |
| Block ×6 | 256 | 256 | 3,144,192 × 6 |
| RMSNorm | 256 | 256 | 256 |
| LM Head | 256 | 4096 | 4,194,304 |
| **Total** | — | — | **~18 млн** |

---

## 🚀 Оптимизации

### Gradient Checkpointing
```python
# Экономит до 50% VRAM на обучении
if self.use_checkpoint and self.training:
    x = checkpoint(block, x, use_reentrant=False)
```

### fp16 Autocast
```python
# Стабильное обучение на RTX 3060
with torch.autocast(device_type='cuda', dtype=torch.float16, enabled=True):
    _, loss = model(x, targets=y)
```

### KV Cache (inference)
```python
# Для быстрой генерации токенов
self.kv_cache = (
    torch.zeros(n_layers, max_seq_len, n_heads, head_dim),
    torch.zeros(n_layers, max_seq_len, n_heads, head_dim)
)
```