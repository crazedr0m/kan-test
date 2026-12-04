# Документация KAN-Transformer

Полная документация находится в [docs/](docs/README.md).

## 📚 Содержание

| Раздел | Описание |
|--------|----------|
| [docs/README.md](docs/README.md) | Обзор проекта |
| [docs/goals.md](docs/goals.md) | Цели и задачи |
| [docs/architecture.md](docs/architecture.md) | Архитектура модели |
| [docs/results.md](docs/results.md) | Достигнутые результаты |
| [docs/plans.md](docs/plans.md) | Планы на будущее (9 приоритетов) |
| [docs/concepts.md](docs/concepts.md) | Концепции и тренды |
| [docs/monitoring.md](docs/monitoring.md) | Мониторинг и визуализация |

## 🏆 Кратко

- **Loss**: 3.7 (10 эпох)
- **Скорость**: 42 токена/сек
- **Параметров**: 18 млн
- **VRAM**: 68 МБ
- **Multi-Cycle**: 3 цикла (новый тренд)
- **KAN**: полиномы Чебышева degree 3
- **CUDA**: Triton kernels, KV Cache, fp16

## 🎯 Планы тестирования на других устройствах

| Устройство | VRAM/RAM | Ожидаемая скорость |
|-----------|----------|-------------------|
| **GTX 1050 Ti** (4 GB) | 68 MB | 25-30 tok/s 🧪 |
| **Mac M1** (8 GB) | 68 MB | 15-20 tok/s 🧪 |

*Последнее обновление: 4 декабря 2026*