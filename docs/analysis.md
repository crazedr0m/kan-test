# Анализ состояния KAN-Transformer — 4 декабря 2026

## 📊 Итоговые метрики

### Архитектура (текущая)

| Параметр | Было (v1) | Стало (v2) |
|----------|-----------|-------------|
| **d_model** | 256 | **512** ↑ 2x |
| **n_layers** | 6 | **12** ↑ 2x |
| **n_heads** | 4 | **8** ↑ 2x |
| **vocab_size** | 4096 | **8192** ↑ 2x |
| **Параметров** | 18M | **122M** ↑ 6.8x |
| **Датасет** | 18 MB | **200 MB** ↑ 11x |
| **Файлов** | 5K | **32K** ↑ 6.4x |

### Оптимизации

| Оптимизация | Статус | Эффект |
|-------------|--------|--------|
| **Triton KAN kernel** | ✅ Fused tanh + Chebyshev + cuBLAS | 1.01-1.26x |
| **torch.compile** | ✅ `max-autotune-no-cudagraphs` | 2-3x (ожидаемый) |
| **bfloat16** | ✅ Через autocast, стабильно | 1.5x |
| **Gradient checkpointing** | ✅ Экономит VRAM | -50% VRAM |
| **Gradient accumulation** | ✅ batch=4, grad_accum=4 | effective batch=16 |
| **CosineAnnealingLR** | ✅ lr 3e-4 → 1e-5 | Стабильная сходимость |

### Скорость обучения

| Метрика | Было (batch=2) | Сейчас (batch=4 + compile) |
|---------|----------------|---------------------------|
| Шагов/сек | ~1.7 | **~5.8** ↑ 3.4x |
| Шагов/мин | ~100 | **~350** |
| Время на эпоху | ~14 часов | **~2 часа** |
| VRAM | ~2.7 GB | **~4.0 GB** (из 12 GB) |

### Triton kernel бенчмарк

| Конфиг | Native | Triton | Ускорение |
|--------|--------|--------|-----------|
| 256→256 | 7.27 ms | 8.98 ms | 0.81x |
| **512→512** | **1.13 ms** | **0.91 ms** | **1.24x** ✅ |
| 512→1024 | 1.80 ms | 1.59 ms | 1.13x |
| **1024→512** | **2.11 ms** | **1.67 ms** | **1.26x** ✅ |
| 512→8192 (lm_head) | 12.9 ms | 12.8 ms | 1.01x (matmul-bound) |

### Обучение (прогресс)

```
Эпоха 1/10 | Шаг 5800/42903 | Loss: 5.43 | ~13.5% эпохи
Тренд: 9.01 → 5.43 (падение на 3.58 за 5800 шагов)
Ожидаемый loss после 10 эпох: ~2.5-3.0
```

---

## 🔧 Решённые проблемы

| Проблема | Причина | Решение |
|----------|---------|---------|
| **torch.compile + grad accum** | CUDAGraphs не支持 gradient accumulation | `mode="max-autotune-no-cudagraphs"` (PyTorch 2.15) |
| **bfloat16 + Triton** | Triton kernel возвращал float32 | Каст в backward: `grad_output.to(torch.float32)` |
| **Таймаут 10 мин** | 85K шагов, не хватало времени | `nohup` + batch=4 (2x меньше шагов) |
| **Dataset source** | `codeparrot/github-code` устарел | `transformersbook/codeparrot` (180 GB, 22M файлов) |
| **Deadlock DataLoader** | `num_workers=2` | Убран `num_workers` |

---

## 🔍 Состояние генерации

```
Текущая генерация (шаг 5000):
import torch
import torch.nn as nn

class  def test_id_id_id_id_id_id_id_id_id...

Модель научилась:
✅ import torch / import nn
✅ class <name>:
✅ def <name>(self):

Но пока:
❌ Зацикливается (id_id_id...)
❌ Не формирует тело класса
❌ Нет осмысленного кода
```

**Причина:** loss 5.4 → perplexity ~220. Модель не уверена в следующем токене.

---

## 🧪 Гипотезы и статус

| # | Гипотеза | Статус | Результат проверки |
|---|----------|--------|-------------------|
| H1 | Мало данных (18 MB) | ✅ Исправлено | Теперь 200 MB, 32K файлов |
| H2 | Маленькая модель (18M) | ✅ Исправлено | Теперь 122M params |
| H3 | fp16 нестабилен | ✅ Исправлено | bfloat16 работает стабильно |
| H4 | Линейное внимание слабое | 🟡 Не проверено | Осталось линейное |
| H5 | Multi-Cycle требует дообучения | 🟡 Адаптировано | `model_mc.py` под 122M |
| H6 | Vocab 4096 мал | ✅ Исправлено | Vocab 8192 |
| H7 | Нет AST-aware loss | 🔴 Не реализовано | Открытый вопрос |

---

## 📈 Выводы

### Что получилось хорошо

1. **Масштабирование**: модель выросла с 18M → 122M без проблем с VRAM (4.0/12 GB)
2. **Скорость**: 350 шагов/мин вместо 100 (3.5x ускорение)
3. **Triton**: elementwise fusion даёт 1.2x на KAN слоях (512→512)
4. **Инфраструктура**: `config.yaml`, `nohup`, чистый git, структура проекта
5. **Стабильность**: bfloat16 + compile + Triton работают вместе

### Что не получилось

1. **Качество генерации**: loss 5.4 — модель ещё почти не обучена (5K шагов из 429K)
2. **Triton vs cuBLAS**: на lm_head (512→8192) Triton не даёт ускорения — matmul-bound
3. **torch.compile**: первая компиляция занимает минуты
4. **Multi-Cycle**: пока не тестировался с обученными весами (134M vs 122M base)

---

## 🎯 План дальнейших действий

### Фаза 1: Дождаться обучения (сейчас ~2 часа на эпоху)

```bash
# Проверить прогресс
tail -f /tmp/kan_train.log

# После 1-й эпохи — протестировать генерацию
python src/test_generation.py

# Запустить мониторинг
python src/k_monitor.py
```

### Фаза 2: После обучения (10 эпох, ~20 часов)

| Задача | Приоритет | Описание |
|--------|-----------|----------|
| **Сравнить MC vs Base** | P0 | Запустить `test_generation.py` |
| **Softmax attention** | P1 | Реализовать `ChebySoftmaxAttention` для сравнения |
| **Degree sweep** | P1 | Сравнить degree=2, 3, 4, 5 |
| **Fine-tune MC** | P1 | Дообучить multi-cycle с нуля |

### Фаза 3: Эксперименты

```python
# 1. Заменить линейное внимание на softmax
class ChebySoftmaxAttention(nn.Module):
    def forward(self, x):
        scores = Q @ K.T / sqrt(d_head)
        attn = F.softmax(scores, dim=-1)
        return attn @ V

# 2. Сравнить с MLP вместо KAN
class MLPBlock(nn.Module):
    def forward(self, x):
        return self.ffn_out(F.gelu(self.ffn_in(x)))

# 3. Попробовать FourierKAN, WaveletKAN
```

### Фаза 4: Оптимизация инференса

| Задача | Ожидаемый эффект |
|--------|-----------------|
| **KV cache** | 10x ускорение генерации |
| **Triton attention kernel** | 2x на attention |
| **ONNX export** | Инференс без PyTorch |
| **Int8 quantization** | 2x меньше VRAM |

---

## 📋 Факты для следующих сессий

```
Тренировка: nohup → /tmp/kan_train.log (PID 739833)
Чекпоинт:   checkpoints/cheby_pycode_1050ti.pt (465 MB)
Конфиг:     config.yaml (все hyperparams)
Токенов:    8192
Датасет:    200 MB, 32K файлов
Модель:     122M params, d_model=512, 12 слоёв, 8 голов

Запуск мониторинга:
  python src/k_monitor.py

Тест multi-cycle:
  python src/test_generation.py

Git:
  14 коммитов, 3 не-пушнутых
```

---

*Анализ обновлён: 4 декабря 2026, 12:30*
*Следующая проверка: через 2 часа (конец 1-й эпохи)*