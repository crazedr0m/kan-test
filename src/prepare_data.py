"""
Сбор датасета Python кода для тренировки KAN-Transformer.

Источники (streaming, без ключей):
1. transformersbook/codeparrot — 180 GB, 22M Python файлов (основной)
2. lvwerra/codeparrot-clean — 50 GB, 5.3M файлов (запасной)
"""
import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_ROOT, 'data')


def _load_dotenv(path=os.path.join(PROJECT_ROOT, '.env')):
    """Подхватить KEY=VALUE из .env (без внешних зависимостей).

    Секреты (HF_TOKEN) хранятся только в .env, который в .gitignore.
    Уже заданные переменные окружения не перезаписываются.
    """
    if not os.path.exists(path):
        return
    with open(path, encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('#') or '=' not in line:
                continue
            key, _, value = line.partition('=')
            key, value = key.strip(), value.strip().strip('"\'')
            if key and value and key not in os.environ:
                os.environ[key] = value


_load_dotenv()

# datasets/huggingface_hub читают HF_TOKEN из окружения автоматически.
from datasets import load_dataset  # noqa: E402  (после загрузки .env)


def collect_from_codeparrot_full(output_path, target_bytes, collected_bytes):
    """
    transformersbook/codeparrot — 180 GB Python кода, 22 млн файлов.
    """
    print("\n📦 Источник: transformersbook/codeparrot (180 GB, 22M файлов)...")

    ds = load_dataset("transformersbook/codeparrot", split="train", streaming=True)

    files_count = 0
    with open(output_path, "a", encoding="utf-8") as f:
        for i, sample in enumerate(ds):
            code = sample.get("content", "")
            if 200 < len(code) < 30000:
                f.write(code + "\n<eos>\n")
                collected_bytes += len(code.encode("utf-8"))
                files_count += 1

                if files_count % 2000 == 0:
                    print(f"   Файлов: {files_count} | Размер: {collected_bytes / (1024*1024):.1f} MB")
                    sys.stdout.flush()

                if collected_bytes >= target_bytes:
                    break

    print(f"   → {files_count} файлов добавлено ({collected_bytes / (1024*1024):.1f} MB)")
    return collected_bytes


def collect_from_codeparrot_clean(output_path, target_bytes, collected_bytes):
    """
    lvwerra/codeparrot-clean — 50 GB, 5.3M файлов.
    """
    print("\n📦 Источник: lvwerra/codeparrot-clean (50 GB, 5.3M файлов)...")

    ds = load_dataset("lvwerra/codeparrot-clean", split="train", streaming=True)

    files_count = 0
    with open(output_path, "a", encoding="utf-8") as f:
        for i, sample in enumerate(ds):
            code = sample.get("content", "")
            if 200 < len(code) < 30000:
                f.write(code + "\n<eos>\n")
                collected_bytes += len(code.encode("utf-8"))
                files_count += 1

                if files_count % 2000 == 0:
                    print(f"   Файлов: {files_count} | Размер: {collected_bytes / (1024*1024):.1f} MB")
                    sys.stdout.flush()

                if collected_bytes >= target_bytes:
                    break

    print(f"   → {files_count} файлов добавлено ({collected_bytes / (1024*1024):.1f} MB)")
    return collected_bytes


def collect_ml_code(target_size_mb=200):
    output_path = os.path.join(DATA_DIR, "ml_dataset.txt")

    # Удаляем старый файл
    if os.path.exists(output_path):
        os.remove(output_path)
        print(f"🗑 Удалён старый {output_path}")

    target_bytes = target_size_mb * 1024 * 1024
    collected_bytes = 0

    print(f"🎯 Цель: {target_size_mb} MB Python кода\n")

    # Источник 1: transformersbook/codeparrot (180 GB)
    if collected_bytes < target_bytes:
        collected_bytes = collect_from_codeparrot_full(output_path, target_bytes, collected_bytes)

    # Источник 2: lvwerra/codeparrot-clean (50 GB)
    if collected_bytes < target_bytes:
        collected_bytes = collect_from_codeparrot_clean(output_path, target_bytes, collected_bytes)

    # Итог
    total_files = 0
    if os.path.exists(output_path):
        with open(output_path, "r") as f:
            total_files = f.read().count("<eos>\n")

    print(f"\n{'=' * 50}")
    print(f"✅ Готово!")
    print(f"   Файлов: {total_files}")
    print(f"   Размер: {collected_bytes / (1024*1024):.1f} MB")
    print(f"   Путь: {output_path}")
    print(f"{'=' * 50}")


if __name__ == "__main__":
    collect_ml_code()