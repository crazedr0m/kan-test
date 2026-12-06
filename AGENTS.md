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
- **Оптимизация**: torch.compile (`max-autotune-no-cudagraphs`), gradient checkpointing, bfloat16
- **Параметров**: ~122 млн (base) / ~134 млн (multi-cycle)
- **VRAM при обучении**: ~4.8-5.9 GB (batch=8), максимум 12 GB
- **Датасет**: 200 MB, 32K Python файлов (codeparrot)

## Conventions

- Модель: `src/model.py` — `PyCodeChebyKAN` использует `FastChebyKANLayer` с полиномами Чебышева
- Тренинг: `bfloat16` для стабильности градиентов, `CosineAnnealingLR`, `clip_grad_norm=1.0`
- Batch size: 8, `grad_accum=2` (effective batch = 16), настраивается в `config.yaml`
- Все hyperparams — в корневом `config.yaml` (менять без правки кода)
- `resume: true` в конфиге = warm start из чекпоинта (не с нуля)
- Датасет хранится в `data/ml_dataset.txt`, токенизатор — `data/py_kan_tok.json`
- Чекпоинт: `checkpoints/cheby_pycode_1050ti.pt`, лог обучения — `outputs/logs/train.log`
- Triton kernel: `src/kernels.py` — elementwise fusion (tanh+Chebyshev), 1.2x на 512→512

## Секреты и git-хуки

- Секреты **только** в `.env` (в `.gitignore`, права `600`); шаблон — `.env.example`
- `src/prepare_data.py` сам читает `.env` (без `python-dotenv`); `HF_TOKEN` подхватывается `huggingface_hub`
- Pre-commit хук `.githooks/pre-commit` блокирует коммит с токенами/ключами:
  - включить в клоне: `git config core.hooksPath .githooks`
  - обход ложного срабатывания: `SKIP_SECRET_SCAN=1 git commit ...`
- История репозитория очищена от старого HF-токена (git-filter-repo); токен ротирован

## Local models (Ollama) — для WSP

- Хранилище: `/tank/home/giv/AI/data/ollama/models` (~456 GB)
- Каталог моделей и идеи применения: **`docs/ollama-models.md`**
- Ключевое для 3060 (влезает): `qwen2.5-coder:7b/14b`, `qwen3-embedding:0.6b`, `bge-m3`
- Запуск: `OLLAMA_MODELS=/tank/home/giv/AI/data/ollama/models ollama serve`

## Pitfalls

- Не редактируйте `*.pt` веса вручную — перезаписывайте тренировкой
- `data/` и `checkpoints/` игнорируются в `.gitignore` — не коммитьте их
- Полиномы Чебышева чувствительны к нормализации — не используйте fp16
- Без `clip_grad_norm` градиенты взрываются на больших batch
- `use_checkpoint=True` экономит VRAM, но отключается при `torch.compile`