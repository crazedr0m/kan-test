# KAN-Transformer for Code Generation (RTX 3060 Optimized)

Тренированный KAN-трансформер для генерации Python-кода. Работает на RTX 3060 (12 ГБ VRAM).

## Dev environment

- Python 3.12, `.venv` уже активирован в `/tank/home/giv/workspace/kan-test/.venv`
- Зависимости в `requirements.txt`: `torch>=2.4.0`, `tokenizers>=0.19.0`, `datasets`, `triton`
- GPU: CUDA 13.2 (`torch.cuda.is_available() == True`)
- VRAM: 12 GB (RTX 3060), свободно ~11.9 GB

## Project structure

```
kan-test/
├── src/              # Исходный код (git)
│   ├── model.py      # PyCodeChebyKAN — базовая модель (d_model=512, 12 слоёв)
│   ├── model_mc.py   # Multi-Cycle внимание (3 цикла, 21M params)
│   ├── train.py      # Обучение
│   ├── k_monitor.py  # Мониторинг и визуализация
│   ├── kernels.py    # Triton kernels (экспериментальные)
│   ├── prepare_data.py      # Сбор датасета
│   ├── train_tok.py         # Сборка BPE токенизатора
│   └── test_generation.py   # Тестирование генерации
├── docs/             # Документация (git)
├── data/             # Данные (не в git)
├── checkpoints/      # Веса модели (не в git)
└── outputs/          # Артефакты, визуализации (не в git)
```

## Build & test

```bash
# 1. Собрать датасет (200 MB Python кода)
python src/prepare_data.py

# 2. Собрать токенизатор (BPE, 8192 vocab)
python src/train_tok.py

# 3. Обучить модель (d_model=512, 12 слоёв, 10 эпох)
python src/train.py

# 4. Протестировать multi-cycle
python src/test_generation.py

# 5. Визуализировать мониторинг
python src/k_monitor.py

# 6. Бенчмарк Triton kernels
python src/kernels.py
```

## Model specs

- **Архитектура**: PyCodeChebyKAN, d_model=512, n_layers=12, n_heads=8
- **KAN**: FastChebyKANLayer, полиномы Чебышева degree=3
- **Внимание**: Линейное (ChebyRoPEAttention) с RoPE позиционным кодированием
- **Токенизатор**: BPE, vocab_size=8192, ByteLevel
- **Оптимизация**: torch.compile (mode=reduce-overhead), gradient checkpointing
- **Параметров**: ~90 млн
- **VRAM**: ~500 MB

## Conventions

- Модель: `src/model.py` — `PyCodeChebyKAN` использует `FastChebyKANLayer` с полиномами Чебышева
- Тренинг: `bfloat16` для стабильности градиентов, `CosineAnnealingLR`, `clip_grad_norm=1.0`
- Batch size: 2 (идеально для 4 ГБ VRAM), `grad_accum=8`
- Датасет хранится в `data/ml_dataset.txt`, токенизатор — `data/py_kan_tok.json`
- Чекпоинт: `checkpoints/cheby_pycode_1050ti.pt`
- Triton kernel: `src/kernels.py` — точный, но медленнее cuBLAS (использовать для отладки)

## Pitfalls

- Не редактируйте `*.pt` веса вручную — перезаписывайте тренировкой
- `data/` и `checkpoints/` игнорируются в `.gitignore` — не коммитьте их
- Полиномы Чебышева чувствительны к нормализации — не используйте fp16
- Без `clip_grad_norm` градиенты взрываются на больших batch
- `use_checkpoint=True` экономит VRAM, но отключается при `torch.compile`