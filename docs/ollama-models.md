# Локальные модели Ollama (для WSP и экспериментов)

**Путь:** `/tank/home/giv/AI/data/ollama/models`
**Объём:** ~456 GB
**Формат:** стандартное хранилище Ollama (`blobs/`, `manifests/`)

> Ollama использует это хранилище напрямую. Запуск: `OLLAMA_MODELS=/tank/home/giv/AI/data/ollama/models ollama serve`, затем `ollama run <model>`.

---

## 🎯 Релевантные для WSP

### Код-модели (генерация весов/кода)

| Модель | Размер | Комментарий |
|--------|--------|-------------|
| **qwen3-coder/30b** | 30B | Сильнейшая локальная код-модель (MoE 3B active) |
| **qwen3-coder/30b-a3b-q4_K_M** | 30B MoE | Q4-квант, ~18 GB — не влезет целиком на 3060 |
| **qwen3-coder-next/latest** | — |下一代 код-модель |
| **qwen2.5-coder/32b** | 32B | Большая, для оффлоада на CPU/большую VRAM |
| **qwen2.5-coder/14b** | 14B | Q4 ~9 GB — **влезает на 3060** |
| **qwen2.5-coder/7b** | 7B | ~4.5 GB — комфортно на 3060 |
| **qwen2.5-coder/3b** | 3B | ~2 GB — быстрая |
| **qwen2.5-coder/1.5b** | 1.5B | ~1 GB — для тестов |
| **deepseek-coder-v2/16b** | 16B | Q4 ~9-10 GB — на грани 3060 |
| **codestral/latest** | 22B | Mistral code model |
| **devstral/24b** | 24B | Агентная код-модель |
| **phind-codellama/latest** | 34B | Старая, но хорошая для кода |
| **deepseek-coder/latest** | 1.3B | Лёгкая |

### Embedding-модели (RAG по коду / WSP-пространство)

| Модель | Размер | Комментарий |
|--------|--------|-------------|
| **qwen3-embedding/8b** | 8B | Лучшее качество, ~6 GB |
| **qwen3-embedding/4b** | 4B | Баланс |
| **qwen3-embedding/0.6b** | 0.6B | Быстрая |
| **bge-m3/latest** (+ q8_0) | 0.6B | Мультиязычная, популярная |
| **nomic-embed-text** (+ v2-moe) | 0.1-0.5B | Лёгкая |
| **mxbai-embed-large** | 0.3B | Хорошая англ. |
| **bge-large** | 0.3B | Классика |
| **paraphrase-multilingual** | — | Мультиязычная |

### Reasoning / дистилляция

| Модель | Размер |
|--------|--------|
| **qwen3.8/27b**, **qwen3.6/35b** | крупные |
| **qwen3.5/9b, 4b, 2b, 0.8b** | семейство |
| **qwen3/14b, 8b** | семейство |
| **deepseek-r1/32b, 14b, 8b** | reasoning |
| **gpt-oss/20b** | OpenAI OSS |
| **glm4/latest**, **hermes3**, **mistral-nemo** | general |
| **llama3.1/8b**, **gemma2/9b**, **gemma4/12b**, **phi4-mini** | general |

### Специальные

| Модель | Назначение |
|--------|-----------|
| **qwen2.5vl/3b, latest** | Vision (скриншоты кода/диаграмм) |
| **llava-llama3** | Vision |
| **lfm3 / lfm3-audio / lfm3-omni** | Liquid AI, аудио/мультимодал |
| **nemotron-3.5-bolt/e4b** | NVIDIA |
| **nemotron-3.5-embed/1b** | Embedding |
| **d1/2b**, **clef/27b**, **clef-flash**, **phonon**, **bonsai-2** | прочие |

---

## 💾 Что влезает на RTX 3060 (12 GB VRAM)

Прибл. бюджет для inference: **~11 GB** (Q4-кванты).

| Влезает комфортно | На грани | Не влезает (нужен CPU-offload / другая карта) |
|-------------------|----------|-----------------------------------------------|
| qwen2.5-coder 1.5b/3b/7b/14b | qwen2.5-coder 32b (Q4) | qwen3-coder 30b |
| qwen3.5 0.8b/2b/4b/9b | deepseek-coder-v2 16b | qwen3.6 35b |
| qwen3 8b/14b | deepseek-r1 14b | qwen3.8 27b |
| qwen3-embedding 0.6b/4b/8b | gemma4 12b | clef 27b |
| bge-m3, nomic, mxbai | devstral 24b | qwen2.5-coder 32b (full) |
| phi4-mini, gemma2 9b | codestral 22b | gpt-oss 20b (full) |

> Для WSP-экспериментов на 3060 практичнее всего: **qwen2.5-coder:7b / 14b** (генерация) + **qwen3-embedding:0.6b / bge-m3** (эмбеддинги).

---

## 🔗 Как использовать в проекте

### Проверить, что видит Ollama

```bash
OLLAMA_MODELS=/tank/home/giv/AI/data/ollama/models ollama list
```

### Запустить сервер с этим хранилищем

```bash
export OLLAMA_MODELS=/tank/home/giv/AI/data/ollama/models
ollama serve
```

### API (OpenAI-совместимый)

```bash
curl http://localhost:11434/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"qwen2.5-coder:14b","messages":[{"role":"user","content":"write quicksort"}]}'
```

### Python

```python
from openai import OpenAI
client = OpenAI(base_url="http://localhost:11434/v1", api_key="ollama")
r = client.chat.completions.create(
    model="qwen2.5-coder:14b",
    messages=[{"role": "user", "content": "write quicksort"}],
)
print(r.choices[0].message.content)
```

---

## 💡 Идеи применения в WSP (Weight Space Programming)

1. **Учитель для дистилляции**: использовать qwen2.5-coder:14b как oracle для генерации эталонного кода, на котором обучать/оценивать нашу KAN-модель.
2. **Генератор данных**: синтетические Python-задачи для расширения датасета.
3. **Эмбеддинги для retrieval**: bge-m3 / qwen3-embedding для поиска похожего кода (RAG), чтобы обогащать контекст.
4. **Weight-space prior**: WSP часто строит гиперсеть, порождающую веса. Код-LLM может генерировать *структуру* или *инициализацию* подсетей.
5. **Оценка качества генерации**: LLM-as-judge (qwen2.5-coder) для автоматической проверки сгенерированного кода.

> ⚠️ Хранилище принадлежит частично `root` (manifests-v2, metadata). Для записи/обновления моделей может понадобиться sudo.

---

*Зафиксировано: 6 декабря 2026*
