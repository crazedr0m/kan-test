# Планы на будущее

## 🔴 Приоритет 1: Дообучение multi-cycle модели

- [ ] Завершить обучение текущей модели (10 эпох)
- [ ] Загрузить multi-cycle архитектуру и дообучить
- [ ] Сравнить качество с baseline
- [ ] Оптимизировать hyperparameters для multi-cycle

---

## 🔴 Приоритет 2: Оптимизация inference

- [ ] Triton kernel для ChebyKAN forward
- [ ] Fused kernel для multi-cycle attention
- [ ] Flash Attention 2 для RTX 3060
- [ ] TensorRT оптимизация
- [ ] ONNX экспорт

---

## 🟡 Приоритет 3: Улучшение датасета

- [ ] Добавить больше Python кода из The Stack
- [ ] Добавить примеры из Jupyter Notebooks
- [ ] Добавить ML библиотеки (torch, numpy, sklearn)
- [ ] Data augmentation (noise, dropout)
- [ ] Сбалансировать по категориям (функции, классы, тесты)

---

## 🟡 Приоритет 4: Мониторинг и отладка

- [ ] Dashboard в реальном времени
- [ ] Web UI для визуализации
- [ ] Автоматическое сохранение метрик
- [ ] Alerting при проблемах
- [ ] Сравнение метрик между версиями

---

## 🟢 Приоритет 5: Архитектурные улучшения

- [ ] Flash Attention для multi-cycle
- [ ] Hierarchical attention (иерархическая обработка)
- [ ] Cross-attention между циклами
- [ ] Weight sharing между циклами
- [ ] Эксперименты с degree=5 для полиномов

---

## 🟢 Приоритет 6: Production ready

- [ ] Triton inference server
- [ ] ONNX export
- [ ] TensorRT optimization
- [ ] Docker image
- [ ] API для генерации кода
- [ ] CI/CD pipeline
- [ ] **Тестирование на разных устройствах:**
  - [ ] **NVIDIA GTX 1050 Ti (4 GB VRAM)** — минимальные требования, проверка работоспособности
  - [ ] **Apple Mac M1 (8 GB RAM)** — ARM + Metal Performance Shaders
  - [ ] Сравнение скорости и качества на всех платформах
  - [ ] Оптимизация под каждую платформу (TFLite, CoreML, CUDA)

---

### 🧪 План тестирования на GTX 1050 Ti (4 GB) и Mac M1 (8 GB)

#### Цель
Проверить, что модель работает на слабых устройствах и сравнить производительность.

#### Инструмент
```python
# inference_benchmark.py
def benchmark(model, device, prompt, max_tokens=100):
    """
    Тестирует inference на заданном устройстве.
    
    Args:
        model: KAN модель
        device: 'cuda:0', 'mps', 'cpu'
        prompt: начальный промпт
        max_tokens: сколько токенов сгенерировать
    
    Returns:
        dict: {speed, vram_peak, tokens_generated, quality_score}
    """
    start = time.time()
    result = model.generate(prompt, max_new_tokens=max_tokens)
    elapsed = time.time() - start
    
    return {
        'speed': max_tokens / elapsed,  # tok/s
        'vram_peak': get_vram_usage(),  # MB
        'tokens_generated': max_tokens,
        'result': result,
    }
```

#### Ожидаемые результаты

| Устройство | VRAM/RAM | Ожидаемая скорость | Ожидаемое качество |
|-----------|----------|-------------------|-------------------|
| **RTX 3060** (12 GB) | 68 MB | 42 tok/s | ✅ Полное |
| **GTX 1050 Ti** (4 GB) | 68 MB | 25-30 tok/s | ⚠️ С понижением точности |
| **Mac M1** (8 GB) | 68 MB | 15-20 tok/s | ⚠️ Через MPS backend |
| **Mac M1** (CPU) | 256 MB | 5-10 tok/s | ⚠️ Только CPU inference |

#### Возможные проблемы и решения

| Проблема | Решение |
|----------|---------|
| GTX 1050 Ti не поддерживает bfloat16 | Использовать fp32 или fp16 |
| Mac M1 нет CUDA | Использовать MPS backend |
| Мало RAM на Mac (8 GB) | Уменьшить batch_size=1 |
| Ошибки совместимости PyTorch | Проверить версию torch (≥2.0) |

---

## 🔬 Приоритет 7: Исследование архитектур KAN

### 7.1 Сравнение реализаций KAN (кроме B-spline)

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

### 7.2 Троичные веса (Ternary Weights)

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

### 7.3 Комбинации слоёв (Hybrid KAN)

**Идея:** Разные типы KAN слоёв в одной модели для разных задач.

| Конфигурация | Слои | Для чего |
|-------------|------|----------|
| **Cheby+Ternary** | ChebyKAN (early) + Ternary KAN (late) | Скорость + качество |
| **Fourier+Cheby** | Fourier (вход) + Cheby (выход) | Периодические + гладкие функции |
| **Ternary+Fourier+Cheby** | 3 типа слоёв | Универсальная |
| **Adaptive KAN** | Выбор типа слоя автоматически | AutoML подход |
| **Mixture of KANs** | Ensemble разных KAN | Ансамблевое обучение |

### 7.4 Метрики сравнения

| Метрика | Инструмент | Цель |
|---------|-----------|------|
| **Loss** | TrainingMonitor | < 3.0 |
| **Perplexity** | eval.py | < 20 |
| **BLEU score** | nltk | > 0.3 |
| **CodeBLEU** | codebleu | > 0.4 |
| **Syntax accuracy** | ast.parse | > 80% |
| **Inference speed** | timeit | > 50 tok/s |
| **VRAM usage** | nvidia-smi | < 2 GB |

---

## 🧬 Приоритет 8: Weight Space Programming (WSP)

**Weight Space Programming** — программирование в пространстве весов модели. Вместо написания кода, мы обучаем нейронную сеть генерировать веса для другой нейронной сети.

### 8.1 Концепция

```
Традиционный подход:
  Код → Модель → Веса → Inference

Weight Space Programming:
  Цель (задача) → WSP-модель → Генерация весов для KAN → Inference
```

### 8.2 Варианты WSP для наших архитектур

| Вариант | Описание | Применимость |
|---------|----------|--------------|
| **HyperKAN** | Гиперсеть генерирует веса KAN | ✅ Любая KAN архитектура |
| **Weight Evolution** | Эволюция весов через gradient-based search | 🧪 Оптимизация под задачу |
| **Prompt2Weights** | Промпт → веса (zero-shot) | 🧪 Для code generation |
| **Weight Interpolation** | Интерполяция между разными чекпоинтами | 🧪 Смешивание стилей |
| **Meta-Learning WSP** | Обучение обучению весов | 🧪 Для few-shot code gen |

### 8.3 WSP для наших разных архитектур

| Архитектура | WSP подход | Ожидаемый результат |
|-------------|-----------|---------------------|
| **ChebyKAN** (наш) | HyperChebyKAN — гиперсеть генерирует коэффициенты полиномов | Настройка под задачу |
| **FourierKAN** | HyperFourier — генерация частот и амплитуд | Адаптация под периодические паттерны |
| **Ternary ChebyKAN** | Binary WSP — генерация ternary весов {-1,0,+1} | Экстремальная компрессия |
| **Multi-Cycle** | CycleWeight — генерация cycle buffer весов | Динамическая настройка циклов |
| **Hybrid KAN** | MixtureWSP — выбор типа слоя под задачу | AutoML в весовом пространстве |

### 8.4 План экспериментов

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

### 8.5 Ожидаемые результаты

| Метрика | Без WSP | С WSP |
|---------|---------|-------|
| **Адаптация под задачу** | Требует дообучения | Zero-shot |
| **Quality (BLEU)** | 0.3 | 0.35+ |
| **Размер модели** | 34 MB | 34 MB + WSP (5 MB) |
| **Inference speed** | 42 tok/s | 40 tok/s |
| **Few-shot learning** | ❌ | ✅ 1-5 примеров |

---

## 📅 Приоритет 9: Прочее

- [ ] Интеграция с VSCode extension
- [ ] Web demo (Gradio/Streamlit)
- [ ] API документация
- [ ] Примеры использования
- [ ] Бенчмаркинг против GPT-2, CodeGen, CodeBERT