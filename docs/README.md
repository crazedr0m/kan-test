# KAN-Transformer для Генерации Кода

**Версия**: 2.0 (Multi-Cycle + CUDA Optimized)  
**GPU**: NVIDIA GeForce RTX 3060 (12 GB VRAM)  
**Язык**: Python 3.12, PyTorch 2.4+

---

## 📋 Структура документации

```
docs/
├── README.md          # Этот файл — обзор проекта
├── goals.md           # Цели и задачи проекта
├── architecture.md    # Архитектура модели
├── results.md         # Достигнутые результаты
├── plans.md           # Планы на будущее
├── concepts.md        # Концепции и тренды
└── monitoring.md      # Мониторинг и визуализация
```

## 🎯 Краткое описание

KAN-Transformer — гибридная архитектура для генерации Python-кода, использующая **полиномы Чебышева (KAN)** вместо стандартных MLP. Оптимизировано для GPU с ограниченной памятью (4-12 ГБ VRAM).

### Ключевые особенности:
- **KAN слои**: полиномы Чебышева degree 3-4
- **Линейное внимание**: O(n) сложность вместо O(n²)
- **Multi-Cycle Attention**: 3 цикла внутри блока (новый тренд)
- **CUDA оптимизации**: Triton kernels, KV Cache, fp16
- **Мониторинг**: визуализация формул и метрик

## 🏆 Текущие метрики

| Метрика | Значение |
|---------|----------|
| Loss | 3.7 (10 эпох) |
| Скорость inference | 42 токена/сек |
| Параметров | 18 млн |
| VRAM | 68 МБ |
| Размер чекпоинта | 34 МБ |
| Словарь | 4096 токенов |

## 🔧 Быстрый старт

```bash
# 1. Установка зависимостей
pip install -r requirements.txt

# 2. Подготовка датасета
python src/prepare_data.py

# 3. Создание токенизатора
python src/train_tok.py

# 4. Обучение модели
python src/train_and_test.py

# 5. Тестирование с мониторингом
python src/k_monitor.py
```

## 📚 Документация по файлам

| Файл | Назначение |
|------|-----------|
| `src/model.py` | Базовая модель KAN-Transformer |
| `src/model_final_fixed.py` | Multi-Cycle внимание |
| `src/model_cuda_kernels.py` | CUDA оптимизации |
| `src/k_monitor.py` | Мониторинг и визуализация |
| `src/train_and_test.py` | Обучение и тестирование |
| `src/prepare_data.py` | Сбор датасета |
| `src/train_tok.py` | Обучение токенизатора |