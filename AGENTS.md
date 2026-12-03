# KAN-Transformer for Code Generation (1050 Ti Optimized)

Тренированный KAN-трансформер для генерации Python-кода. Работает на RTX 3060/1050 Ti (4-12 ГБ VRAM).

## Dev environment

- Python 3.12, `.venv` уже активирован в `/tank/home/giv/workspace/kan-test/.venv`
- Зависимости в `requirements.txt`: `torch>=2.4.0`, `tokenizers>=0.19.0`, `datasets`
- GPU: CUDA 13.2 (`torch.cuda.is_available() == True`)

## Build & test

Нет формальных тестов — проект использует `train_and_test.py` для валидации.

```bash
# 1. Подготовить датасет (60 МБ ML-кода из The Stack)
python src/prepare_data.py

# 2. Создать токенизатор (BPE, 4096 vocab)
python src/build_tokenizer.py

# 3. Тренировать и тестировать модель
python src/train_and_test.py

# 4. Альтернатива: простая тренировка с RTX 3060
python src/train_tok.py

# 5. Финальная донастройка weights (teach-rtx3060)
python src/teach-rtx3060.py
```

## Conventions

- Модель: `src/model.py` — `PyCodeChebyKAN` использует `FastChebyKANLayer` с полиномами Чебышева (degree 3-4)
- Тренинг: `bfloat16` для стабильности градиентов, `CosineAnnealingLR`, `clip_grad_norm=1.0`
- Batch size: 2 (идеально для 4 ГБ VRAM), `grad_accum=8`
- Датасет хранится в `ml_dataset.txt` (Parquet → текст), токенизатор — `py_kan_tok.json`
- Итоговый чекпоинт: `cheby_pycode_1050ti.pt`

## Pitfalls

- Не редактируйте `*.pt` веса вручную — перезаписывайте тренировкой
- `ml_dataset.txt` и `py_kan_tok.json` игнорируются в `.gitignore` — не коммитьте их
- Полиномы Чебышева чувствительны к нормализации — используйте `torch.amp.autocast`
- Без `clip_grad_norm` градиенты взрываются на больших batch
- `use_checkpoint=True` экономит VRAM на training, но замедляет inference
