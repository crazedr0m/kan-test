# Концепции и тренды

## 📚 Содержание

1. [KAN (Kolmogorov-Arnold Networks)](#1-kan-kolmogorov-arnold-networks)
2. [Multi-Cycle Attention](#2-multi-cycle-attention)
3. [Weight Space Programming](#3-weight-space-programming)
4. [Линейное внимание](#4-линейное-внимание)
5. [RoPE позиционное кодирование](#5-rope-позиционное-кодирование)
6. [Троичные веса (Ternary Weights)](#6-троичные-веса-ternary-weights)

---

## 1. KAN (Kolmogorov-Arnold Networks)

### Теорема Колмогорова-Арнольда

Любая непрерывная функция многих переменных может быть представлена как суперпозиция непрерывных функций одной переменной и операции сложения:

```math
f(x₁, ..., xₙ) = Σ_{q=1}^{2n+1} Φ_q( Σ_{p=1}^n φ_{q,p}(x_p) )
```

### KAN vs MLP

| Характеристика | MLP | KAN |
|---------------|-----|-----|
| **Активация** | Фиксированная (ReLU, GELU) | Обучаемая (полиномы, splines) |
| **Параметры** | Веса на рёбрах | Функции на рёбрах |
| **Интерпретируемость** | Низкая | Высокая (можно визуализировать) |
| **Accuracy/Параметр** | Ниже | Выше |
| **Сложность обучения** | Низкая | Средняя |

### Полиномы Чебышева (наш выбор)

```python
T_0(x) = 1                    # Identity
T_1(x) = x                    # Linear
T_2(x) = 2x² - 1              # Quadratic
T_3(x) = 4x³ - 3x             # Cubic
T_n(x) = 2x·T_{n-1}(x) - T_{n-2}(x)  # Рекуррентно
```

**Преимущества:**
- Ортогональны на [-1, 1]
- Равномерная аппроксимация
- Численно стабильны
- Быстрое вычисление через рекурсию

### Другие реализации KAN

| Тип | Базис | Преимущества |
|-----|-------|--------------|
| **ChebyKAN** | Полиномы Чебышева | Ортогональность, скорость |
| **FourierKAN** | Ряды Фурье | Периодические функции |
| **WaveletKAN** | Вейвлеты | Multi-scale анализ |
| **RationalKAN** | Рациональные функции | Полюса и нули |
| **JacobiKAN** | Полиномы Якоби | Гибкость |
| **LaguerreKAN** | Полиномы Лагерра | Бесконечные интервалы |
| **HermiteKAN** | Полиномы Эрмита | Вероятностные распределения |
| **LegendreKAN** | Полиномы Лежандра | Равномерная аппроксимация |

---

## 2. Multi-Cycle Attention

### Что это?

Multi-Cycle Attention — новый тренд в архитектуре трансформеров, когда внутри одного блока выполняется **несколько проходов внимания** (циклов) с **cross-layer communication**.

### Зачем это нужно?

```python
# Стандартное внимание (single pass):
x → Attn(x) → x'  # Один проход

# Multi-cycle attention:
x → Attn₁(x) → Attn₂(x') → Attn₃(x'') → x'''  # Три прохода
```

**Преимущества:**
- Улучшенное понимание контекста
- Лучшая обработка длинных зависимостей
- Возможность итеративного уточнения

### Архитектура

```python
for cycle in range(n_cycles):
    # Cross-layer communication
    if cycle > 0:
        cycle_out = out + 0.1 * (prev_cycle_out - out)
    else:
        cycle_out = out
    
    # Attention
    cycle_out = attention(cycle_out)
    
    # Update buffer
    cycle_buffer[:, :T] = cycle_out.mean(dim=1)
    
# Aggregate
final = mean(cycle_outputs) + 0.5 * residual
```

---

## 3. Weight Space Programming (WSP)

### Что это?

**Weight Space Programming** — программирование в пространстве весов нейронной сети. Вместо написания кода, мы **генерируем веса** для другой модели.

### Концепция

```python
# Традиционный подход:
def generate_code(prompt):
    return model.generate(prompt)  # Генерация кода

# Weight Space Programming:
def weight_space_program(task):
    """
    Генерирует веса для KAN модели под конкретную задачу.
    """
    weights = WSP_model(task)
    model.load_state_dict(weights)
    return model.generate(task_prompt)
```

### Применение к KAN

| Компонент | WSP подход |
|-----------|-----------|
| **ChebyKAN** | Гиперсеть генерирует коэффициенты полиномов |
| **FourierKAN** | Генерация частот и амплитуд |
| **Ternary KAN** | Генерация ternary весов {-1,0,+1} |
| **Multi-Cycle** | Генерация cycle buffer весов |

---

## 4. Линейное внимание

### Проблема стандартного внимания

Стандартное внимание имеет сложность **O(n²)**, что делает его непрактичным для длинных последовательностей (> 1000 токенов).

### Решение: линейное внимание

```python
# Стандартное внимание:
scores = softmax(Q @ K^T / sqrt(d)) @ V  # O(n²)

# Линейное внимание:
Q' = φ(Q)  # Feature map
K' = φ(K)  # Feature map
V' = V

# O(n) сложность:
KV = K' ⊗ V  # Outer product
KV_cumsum = cumsum(KV)
K_cumsum = cumsum(K')
out = (Q' @ KV_cumsum) / (Q' @ K_cumsum)
```

**Наша реализация:**
```python
# Обучаемое полиномиальное ядро вместо softmax
q_feat = F.silu(kernel_kan(q)) + 1.0
k_feat = F.silu(kernel_kan(k)) + 1.0

# Каузальное линейное внимание
kv = einsum("bhtd,bhtm->bhtdm", k_feat, v)
kv_cumsum = cumsum(kv, dim=2)
k_cumsum = cumsum(k_feat, dim=2)

z = 1.0 / (einsum("bhtd,bhtd->bht", q_feat, k_cumsum) + 1e-6)
out = einsum("bhtd,bhtdm,bht->bhtm", q_feat, kv_cumsum, z)
```

---

## 5. RoPE позиционное кодирование

### Что это?

**Rotary Position Embedding (RoPE)** — позиционное кодирование через вращение векторов в комплексной плоскости.

### Математика

```python
def apply_rope(x, cos, sin):
    """
    RoPE: вращает пары компонент вектора.
    
    x = [x₁, x₂, x₃, x₄, ...]
    rotate(x) = [x₁·cos - x₂·sin, x₂·cos + x₁·sin, ...]
    """
    d = x.shape[-1] // 2
    x1, x2 = x[..., :d], x[..., d:]
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)
```

### Преимущества

- Относительное позиционирование
- Легко экстраполировать на длинные последовательности
- Не добавляет параметров
- Работает с линейным вниманием

---

## 6. Троичные веса (Ternary Weights)

### Что это?

Использование весов из множества **{-1, 0, +1}** вместо float32.

### Квантование

```python
# Float32 → Ternary
def quantize_to_ternary(weights):
    """
    Квантует float32 веса в {-1, 0, +1}.
    
    Strategy:
    - Порог: threshold = 0.7 * mean(|w|)
    - Если |w| < threshold: 0
    - Если w > 0: +1
    - Если w < 0: -1
    """
    threshold = 0.7 * torch.mean(torch.abs(weights))
    return torch.where(
        torch.abs(weights) > threshold,
        torch.sign(weights),
        torch.tensor(0.0)
    )
```

### Преимущества

| Метрика | Float32 | Ternary |
|---------|---------|---------|
| **Память** | 32 бита/вес | 2 бита/вес (16x меньше) |
| **Скорость** | FP32 matmul | Bit operations |
| **VRAM (18M params)** | 68 MB | 4.5 MB |
| **Inference speed** | 42 tok/s | ~80 tok/s |

### Вызовы

- Потеря точности (0.1-0.3 loss)
- Сложность обучения (straight-through estimator)
- Не все слои хорошо квантуются