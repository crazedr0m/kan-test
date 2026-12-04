# KAN-Transformer for Code Generation

Тренированный KAN-трансформер для генерации Python-кода. Полиномы Чебышева, Multi-Cycle внимание, оптимизация под 1050 Ti.

## 🏗 Структура проекта

```
kan-test/
├── src/              # Исходный код
│   ├── model.py      # Базовая модель (PyCodeChebyKAN)
│   ├── model_mc.py   # Multi-Cycle внимание (3 цикла)
│   ├── train.py      # Обучение модели
│   ├── k_monitor.py  # Мониторинг и визуализация
│   ├── prepare_data.py      # Сбор датасета
│   ├── build_tokenizer.py   # Сборка BPE токенизатора
│   ├── train_tok.py         # Тренировка токенизатора
│   └── test_generation.py   # Тестирование генерации
├── docs/             # Документация
├── data/             # Данные (не в git)
│   ├── ml_dataset.txt       # Датасет Python кода
│   ├── py_kan_tok.json      # BPE токенизатор (4096 vocab)
│   └── extracted/           # Исходные репозитории
├── checkpoints/      # Веса модели (не в git)
│   └── cheby_pycode_1050ti.pt
└── outputs/          # Артефакты (не в git)
    └── viz/          # Визуализации мониторинга
```

## 📊 Текущие результаты

| Метрика | Значение |
|---------|----------|
| Loss (3 эпохи) | 4.3 |
| Параметров | 18M (base) / 21M (MC) |
| Скорость | 138 tok/s (base) / 126 tok/s (MC) |
| VRAM | 68 MB (base) / 83 MB (MC) |

Подробный анализ: [docs/analysis.md](docs/analysis.md)

## 🚀 Быстрый старт

```bash
# 1. Собрать датасет
python src/prepare_data.py

# 2. Собрать токенизатор
python src/build_tokenizer.py

# 3. Обучить модель
python src/train.py

# 4. Протестировать multi-cycle
python src/test_generation.py

# 5. Визуализировать
python src/k_monitor.py
```

## 📚 Документация

- [README](docs/README.md) — обзор проекта
- [Архитектура](docs/architecture.md) — устройство модели
- [Результаты](docs/results.md) — метрики и генерация
- [Планы](docs/plans.md) — roadmap
- [Анализ](docs/analysis.md) — текущее состояние и улучшения
- [Мониторинг](docs/monitoring.md) — визуализация

## ⚙️ Окружение

- Python 3.12, `.venv` активирован
- GPU: RTX 3060 (12 GB VRAM), CUDA 13.2
- Зависимости: `requirements.txt`