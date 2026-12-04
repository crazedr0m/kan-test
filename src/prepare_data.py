"""
Сбор датасета Python кода для тренировки KAN-Transformer.
Собирает из нескольких источников HuggingFace.
"""
from datasets import load_dataset
import os

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data')


def collect_from_stack(output_file, target_bytes, collected_bytes):
    """Собираем Python код из bigcode/the-stack (полная версия)."""
    print("\n📦 Источник: bigcode/the-stack (Python)...")

    ds = load_dataset(
        "bigcode/the-stack",
        data_dir="data/python",
        split="train",
        streaming=True,
        trust_remote_code=True,
    )

    files_count = 0
    with open(output_file, "a", encoding="utf-8") as f:
        for i, sample in enumerate(ds):
            code = sample.get("content", "")
            if 300 < len(code) < 20000:
                f.write(code + "\n<eos>\n")
                collected_bytes += len(code.encode("utf-8"))
                files_count += 1

                if files_count % 500 == 0:
                    print(f"   Файлов: {files_count} | Размер: {collected_bytes / (1024*1024):.1f} MB")

                if collected_bytes >= target_bytes:
                    break

    print(f"   → {files_count} файлов добавлено")
    return collected_bytes


def collect_from_code_search_net(output_file, target_bytes, collected_bytes):
    """Собираем Python из code_search_net."""
    print("\n📦 Источник: code_search_net (Python)...")

    ds = load_dataset(
        "code_search_net",
        split="train",
        streaming=True,
        trust_remote_code=True,
    )

    files_count = 0
    with open(output_file, "a", encoding="utf-8") as f:
        for sample in ds:
            code = sample.get("whole_func_string", "")
            if 100 < len(code) < 10000:
                f.write(code + "\n<eos>\n")
                collected_bytes += len(code.encode("utf-8"))
                files_count += 1

                if files_count % 500 == 0:
                    print(f"   Файлов: {files_count} | Размер: {collected_bytes / (1024*1024):.1f} MB")

                if collected_bytes >= target_bytes:
                    break

    print(f"   → {files_count} функций добавлено")
    return collected_bytes


def collect_ml_code(output_file="data/ml_dataset.txt", target_size_mb=200):
    output_path = os.path.join(DATA_DIR, output_file.replace("data/", ""))

    # Удаляем старый файл, начинаем с нуля
    if os.path.exists(output_path):
        os.remove(output_path)
        print(f"🗑 Удалён старый {output_path}")

    target_bytes = target_size_mb * 1024 * 1024
    collected_bytes = 0

    print(f"🎯 Цель: {target_size_mb} MB Python кода\n")

    # Источник 1: bigcode/the-stack (полный, Python)
    if collected_bytes < target_bytes:
        collected_bytes = collect_from_stack(output_path, target_bytes, collected_bytes)

    # Источник 2: code_search_net (функции)
    if collected_bytes < target_bytes:
        collected_bytes = collect_from_code_search_net(output_path, target_bytes, collected_bytes)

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