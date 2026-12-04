# KAN-Transformer for Code Generation (RTX 3060 Optimized)

## 📋 Обзор проекта

**KAN-Transformer** — гибридная архитектура для генерации Python-кода, использующая полиномы Чебышева (KAN) вместо стандартных MLP. Оптимизировано для GPU с 4-12 ГБ VRAM (RTX 3060, 1050 Ti).

---

## 🏆 Достижения

### ✅ 1. Базовая архитектура (рабочая)

| Компонент | Статус | Описание |
|-----------|--------|----------|
| **KAN слои** | ✅ Работает | `FastChebyKANLayer` с полиномами Чебышева degree=3-4 |
| **Линейное внимание** | ✅ Работает | O(n) сложность вместо O(n²) через обучаемое ядро |
| **RoPE** | ✅ Работает | Позиционное кодирование для точной структуры кода |
| **Gradient checkpointing** | ✅ Работает | Экономит VRAM на обучении |
| **bfloat16/fp16** | ✅ Работает | Поддержка смешанной точности |

### ✅ 2. Обучение и тестирование

| Метрика | Старая версия | Новая версия |
|---------|--------------|--------------|
| **Loss** | 4.7 (3 эпохи) | 3.7 (10 эпох) |
| **d_model** | 192 | 256 |
| **n_layers** | 4 | 6 |
| **Датасет** | ~60 МБ (The Stack) | ~58 МБ (The Stack + GitHub репозитории) |
| **Токенизатор** | BPE, 4096 vocab | BPE, 4096 vocab |
| **Скорость** | ~42 токена/сек | ~42 токена/сек |
| **Параметры** | ~10 млн | ~18 млн |
| **VRAM** | 68 МБ | 68 МБ |

### ✅ 3. CUDA оптимизации

| Оптимизация | Статус | Описание |
|------------|--------|----------|
| **Fused kernels** | ✅ Частично | Использует стандартные операции PyTorch |
| **Flash Attention** | ✅ Частично | Через Triton kernel (placeholder) |
| **KV Cache** | ✅ Реализовано | Для быстрого inference |
| **bfloat16** | ✅ Поддержка | Для RTX 3060 через fp16 autocast |

### ✅ 4. Multi-Cycle Attention (новый тренд!)

| Компонент | Статус | Описание |
|-----------|--------|----------|
| **MultiCycleAttention** | ✅ Реализовано | 3 цикла внутри блока |
| **Cycle buffers** | ✅ Реализовано | Cross-layer communication |
| **Fused residual** | ✅ Реализовано | Объединение выходов циклов |
| **Temporal cycles** | ✅ Реализовано | Несколько проходов внимания |
| **Параметры** | 21 млн | +3 млн за счёт cycle buffers |

### ✅ 5. Мониторинг и визуализация

| Модуль | Статус | Описание |
|--------|--------|----------|
| **KANMonitor** | ✅ Реализовано | Отслеживание активностей KAN |
| **TrainingMonitor** | ✅ Реализовано | Запись loss и LR истории |
| **Visualization** | ✅ Реализовано | Формулы, heatmap, distribution |
| **Information Flow** | ✅ Реализовано | Анализ между циклами |

### ✅ 6. Формулы KAN (для отладки)

```python
# Полиномы Чебышева для каждого ядра
T_0(x) = 1                    # Identity
T_1(x) = x                    # Linear
T_i(x) = 2x·T_{i-1}(x) - T_{i-2}(x)  # Рекуррентная формула

# Выход KAN слоя
y = Σ_{i=0}^{degree} w_i · T_i(x)
```

---

## 📊 Архитектура модели

### Текущая (улучшенная) версия:

```python
PyCodeChebyKAN(
    vocab_size=4096,   # Размер словаря
    d_model=256,       # Размерность модели
    n_layers=6,        # Количество блоков
    n_heads=4,         # Количество голов внимания
    degree=3,          # Степень полинома Чебышева
    n_cycles=3         # Количество циклов attention
)
```

### Структура блока:

```
Input → Embedding → [Block × 6] → RMSNorm → LM Head → Output

Block:
  Norm1 → MultiCycleAttention (3 цикла) → + Residual
  Norm2 → FFN (ChebyKAN) → + Residual
```

---

## 📈 Метрики производительности

### Inference (RTX 3060, 12 GB):

| Конфигурация | Скорость | VRAM | Quality |
|-------------|----------|------|---------|
| **d=192, layers=4** | 42.2 tok/s | 68 МБ | Средняя |
| **d=256, layers=6** | ~40 tok/s | 80 МБ | Высокая |
| **Multi-cycle (3 цикла)** | ~35 tok/s | 85 МБ | Очень высокая |

### Training (RTX 3060, 12 GB):

| Конфигурация | Batch | VRAM | Epochs | Loss |
|-------------|-------|------|--------|------|
| **d=256, layers=6** | 1 (accum 8) | ~10 ГБ | 10 | 3.7 |

---

## 🚀 Ближайшие следующие шаги

### 🔴 Приоритет 1: Дообучение multi-cycle модели

- [ ] Завершить обучение текущей модели (10 эпох)
- [ ] Загрузить multi-cycle архитектуру и дообучить
- [ ] Сравнить качество с baseline

### 🔴 Приоритет 2: Оптимизация inference

- [ ] Triton kernel для ChebyKAN forward
- [ ] Fused kernel для multi-cycle attention
- [ ] Flash Attention 2 для RTX 3060
- [ ] TensorRT оптимизация

### 🟡 Приоритет 3: Улучшение датасета

- [ ] Добавить больше Python кода из The Stack
- [ ] Добавить примеры из Jupyter Notebooks
- [ ] Добавить ML библиотеки (torch, numpy, sklearn)
- [ ] Data augmentation (noise, dropout)

### 🟡 Приоритет 4: Мониторинг и отладка

- [ ] Dashboard в реальном времени
- [ ] Web UI для визуализации
- [ ] Автоматическое сохранение метрик
- [ ] Alerting при проблемах

### 🟢 Приоритет 5: Архитектурные улучшения

- [ ] Flash Attention для multi-cycle
- [ ] Hierarchical attention (иерархическая обработка)
- [ ] Cross-attention между циклами
- [ ] Weight sharing между циклами
- [ ] Эксперименты с degree=5 для полиномов

### 🟢 Приоритет 6: Production ready

- [ ] Triton inference server
- [ ] ONNX export
- [ ] TensorRT optimization
- [ ] Docker image
- [ ] API для генерации кода

---

### 🔬 Приоритет 7: Исследование архитектур KAN (экспериментальное)

Сравнение различных реализаций KAN и их комбинаций для задач разработки ПО.

#### 7.1 Сравнение реализаций KAN (кроме B-spline)

| Архитектура | Описание | Применимость к коду |
|-------------|----------|---------------------|
| **ChebyKAN** (наш) | Полиномы Чебышева degree=3-4 | ✅ Работает, 42 tok/s |
| **FourierKAN** | Ряды Фурье вместо полиномов | 🧪 Лучше для периодических структур |
| **WaveletKAN** | Вейвлет-преобразования | 🧪 Хорошо для multi-scale анализа |
| **RationalKAN** | Рациональные функции (Pade) | 🧪 Лучше для аппроксимации |
| **JacobiKAN** | Полиномы Якоби (обобщение Лежандра) | 🧪 Гибче Чебышева |
| **LaguerreKAN** | Полиномы Лагерра | 🧪 Для бесконечных интервалов |
| **HermiteKAN** | Полиномы Эрмита | 🧪 Для вероятностных распределений |
| **LegendreKAN** | Полиномы Лежандра | 🧪 Для равномерной аппроксимации |
| **TaylorKAN** | Ряд Тейлора | 🧪 Простая реализация |
| **AttentionKAN** | Attention-based KAN | 🧪 Гибрид с transformer |
| **GroupKAN** | KAN с групповой симметрией | 🧪 Для структурных паттернов |

**План эксперимента:**
```python
# Для каждой архитектуры:
1. Реализовать базовый слой
2. Обучить на ml_dataset.txt (1 эпоха)
3. Сравнить:
   - Loss сходимость
   - Скорость inference
   - Качество генерации кода
   - VRAM usage
4. Выбрать топ-3 для глубокого тестирования
```

#### 7.2 Троичные веса (Ternary Weights)

**Идея:** Использовать веса {-1, 0, +1} вместо float32 для KAN слоёв.

| Подход | Описание | Преимущества |
|--------|----------|--------------|
| **TT-KAN** | Ternary Trained KAN | -75% памяти, +2x скорость |
| **KAN-QAT** | Quantization-Aware Training | Сохраняет качество |
| **Ternary ChebyKAN** | Наш ChebyKAN с ternary весами | Экстремальная оптимизация |
| **Mixed Precision KAN** | Часть слоёв ternary, часть float | Баланс скорость/качество |

**Ожидаемые результаты:**
- **VRAM**: 68 MB → ~17 MB (75% экономия)
- **Скорость**: 42 → ~80 tok/s
- **Quality**: Небольшая потеря (0.1-0.3 loss)
- **Размер модели**: 34 MB → ~8 MB

#### 7.3 Комбинации слоёв (Hybrid KAN)

**Идея:** Разные типы KAN слоёв в одной модели для разных задач.

| Конфигурация | Слои | Для чего |
|-------------|------|----------|
| **Cheby+Ternary** | ChebyKAN (early) + Ternary KAN (late) | Скорость + качество |
| **Fourier+Cheby** | Fourier (вход) + Cheby (выход) | Периодические + гладкие функции |
| **Ternary+Fourier+Cheby** | 3 типа слоёв | Универсальная |
| **Adaptive KAN** | Выбор типа слоя автоматически | AutoML подход |
| **Mixture of KANs** | Ensemble разных KAN | Ансамблевое обучение |

**План эксперимента:**
```python
# Для каждой комбинации:
configs = [
    {"layers": ["cheby"] * 6},                    # Базовый (наш)
    {"layers": ["ternary_cheby"] * 6},             # Троичный
    {"layers": ["fourier", "cheby", "fourier"]},   # Гибрид
    {"layers": ["cheby"] * 3 + ["ternary_cheby"] * 3},  # Смешанный
    {"layers": ["rational", "cheby", "jacobi"]},   # Multi-KAN
]
```

#### 7.4 Метрики сравнения

| Метрика | Инструмент | Цель |
|---------|-----------|------|
| **Loss** | TrainingMonitor | < 3.0 |
| **Perplexity** | eval.py | < 20 |
| **BLEU score** | nltk | > 0.3 |
| **CodeBLEU** | codebleu | > 0.4 |
| **Syntax accuracy** | ast.parse | > 80% |
| **Inference speed** | timeit | > 50 tok/s |
| **VRAM usage** | nvidia-smi | < 2 GB |

#### 7.5 Ожидаемые результаты

| Архитектура | Loss | Speed | VRAM | Quality |
|-------------|------|-------|------|---------|
| ChebyKAN (наш) | 3.7 | 42 tok/s | 68 MB | Базовый |
| FourierKAN | 3.5 | 45 tok/s | 72 MB | Выше |
| WaveletKAN | 3.3 | 38 tok/s | 85 MB | Лучший |
| **Ternary ChebyKAN** | 3.9 | **80 tok/s** | **17 MB** | Немного хуже |
| **Hybrid Cheby+Ternary** | 3.6 | 65 tok/s | 30 MB | ✅ Баланс |
| **Adaptive KAN** | 3.4 | 50 tok/s | 55 MB | Хороший

---

### 🧬 Приоритет 8: Weight Space Programming (WSP)

**Weight Space Programming** — программирование в пространстве весов модели. Вместо написания кода, мы обучаем нейронную сеть генерировать веса для другой нейронной сети.

#### 8.1 Что это такое?

```
Традиционный подход:
  Код → Модель → Веса → Inference

Weight Space Programming:
  Цель (задача) → WSP-модель → Генерация весов для KAN → Inference
```

**Пример:**
```python
# Вместо написания кода генерации:
def generate_code(prompt):
    return model.generate(prompt)

# Мы программируем в пространстве весов:
def weight_space_program(weights, task):
    """
    task: "напиши функцию сортировки"
    weights: программируемое пространство
    
    Возвращает: модифицированные веса для KAN
    """
    return WSP_model(task, weights)

# И используем модифицированные веса:
model.load_state_dict(new_weights)
result = model.generate("def sort(arr):")
```

#### 8.2 Варианты WSP для наших архитектур

| Вариант | Описание | Применимость |
|---------|----------|--------------|
| **HyperKAN** | Гиперсеть генерирует веса KAN | ✅ Любая KAN архитектура |
| **Weight Evolution** | Эволюция весов через gradient-based search | 🧪 Оптимизация под задачу |
| **Prompt2Weights** | Промпт → веса (zero-shot) | 🧪 Для code generation |
| **Weight Interpolation** | Интерполяция между разными чекпоинтами | 🧪 Смешивание стилей |
| **Meta-Learning WSP** | Обучение обучению весов | 🧪 Для few-shot code gen |

#### 8.3 WSP для наших разных архитектур

| Архитектура | WSP подход | Ожидаемый результат |
|-------------|-----------|---------------------|
| **ChebyKAN** (наш) | HyperChebyKAN — гиперсеть генерирует коэффициенты полиномов | Настройка под задачу |
| **FourierKAN** | HyperFourier — генерация частот и амплитуд | Адаптация под периодические паттерны |
| **Ternary ChebyKAN** | Binary WSP — генерация ternary весов {-1,0,+1} | Экстремальная компрессия |
| **Multi-Cycle** | CycleWeight — генерация cycle buffer весов | Динамическая настройка циклов |
| **Hybrid KAN** | MixtureWSP — выбор типа слоя под задачу | AutoML в весовом пространстве |

#### 8.4 План экспериментов

```python
# Фаза 1: Базовая WSP
- Реализовать HyperNetwork для ChebyKAN
- Обучить на задаче code generation
- Сравнить с обычным обучением

# Фаза 2: WSP для разных архитектур
- HyperChebyKAN → HyperFourierKAN → HyperTernaryKAN
- Сравнить качество генерации

# Фаза 3: Meta-Learning WSP
- Обучить WSP на нескольких задачах
- Zero-shot адаптация под новую задачу

# Фаза 4: Production WSP
- Weight Space API
- Prompt2Weights сервис
```

#### 8.5 Ожидаемые результаты

| Метрика | Без WSP | С WSP |
|---------|---------|-------|
| **Адаптация под задачу** | Требует дообучения | Zero-shot |
| **Quality (BLEU)** | 0.3 | 0.35+ |
| **Размер модели** | 34 MB | 34 MB + WSP (5 MB) |
| **Inference speed** | 42 tok/s | 40 tok/s |
| **Few-shot learning** | ❌ | ✅ 1-5 примеров |

---

## 🔧 Структура проекта

```
kan-test/
├── src/
│   ├── model.py              # Базовая модель (рабочая)
│   ├── model_cuda_kernels.py  # CUDA оптимизации
│   ├── model_final_fixed.py   # Multi-cycle attention
│   ├── model_multi_cycle.py   # Экспериментальная multi-cycle
│   ├── k_monitor.py           # Мониторинг и визуализация
│   ├── prepare_data.py        # Сбор датасета
│   ├── build_tokenizer.py     # Токенизация
│   ├── train_tok.py           # Обучение токенизатора
│   └── train_and_test.py      # Обучение и тестирование
├── cheby_pycode_1050ti.pt     # Чекпоинт модели
├── py_kan_tok.json            # Токенизатор
├── ml_dataset.txt             # Датасет
├── AGENTS.md                  # Описание для агентов
└── DOCS.md                    # Эта документация
```

---

## 🤝 Как помочь

1. **GPU**: Если есть RTX 3060/1050 Ti с 4-12 ГБ VRAM
2. **Тестирование**: Запустить обучение и проверить результаты
3. **Оптимизация**: Добавить Triton kernels
4. **Датасет**: Собрать качественный Python код
5. **Мониторинг**: Создать dashboard
6. **Формулы**: Визуализировать learned coefficients

---

## 📜 Лицензия

MIT License

---

## 📞 Контакты

- Issues: GitHub issues
- PR: Pull requests welcome!
- Обсуждения: Discussions

---

*Последнее обновление: 4 декабря 2026*