from huggingface_hub import login
from datasets import load_dataset


# Вставьте ваш токен вместо hf_ваш_токен_сюда
login(token="***REMOVED***")

# ***REMOVED***
def collect_ml_code(output_file="data/ml_dataset.txt", target_size_mb=60):
    print("Подключаемся к потоку данных HuggingFace (формат Parquet)...")

    # Используем современный датасет в формате Parquet без legacy-скриптов
    ds = load_dataset(
        "bigcode/the-stack-smol",
        data_dir="data/python",
        split="train",
        streaming=True
    )

    ml_keywords = ("import torch", "import numpy", "import pandas", "from sklearn", "import tensorflow")
    target_bytes = target_size_mb * 1024 * 1024
    collected_bytes = 0
    files_count = 0

    with open(output_file, "w", encoding="utf-8") as f:
        for sample in ds:
            # В этом датасете поле с кодом называется 'content'
            code = sample.get("content", "")

            if 300 < len(code) < 15000 and any(kw in code for kw in ml_keywords):
                f.write(code + "\n<eos>\n")
                collected_bytes += len(code.encode("utf-8"))
                files_count += 1

                if files_count % 200 == 0:
                    print(f"Собрано файлов: {files_count} | Размер: {collected_bytes / (1024*1024):.1f} МБ")

                if collected_bytes >= target_bytes:
                    break

    print(f"Готово! Сохранено {files_count} файлов в {output_file}")

if __name__ == "__main__":
    collect_ml_code()
