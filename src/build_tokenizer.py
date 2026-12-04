from tokenizers import Tokenizer, models, trainers

# Создаём токенизатор BPE
print("Создаём токенизатор BPE (4096 vocab)...")

tokenizer = Tokenizer(models.BPE())

# Настраиваем словарь
trainer = trainers.BpeTrainer(
    vocab_size=4096,
    dropout=0.1,  # Dropout для устойчивости
    vocab_error_new_token=False,
)

# Обучаем на датасете
with open("data/ml_dataset.txt", "r", encoding="utf-8") as f:
    text = f.read()

tokenizer.train_from_iterator([text], trainer=trainer)

# Сохраняем
tokenizer.save("data/py_kan_tok.json")
print(f"Токенизатор создан! Словарь: {tokenizer.get_vocab_size()} токенов")

# Проверим
test_text = "import torch\nimport numpy as np\nprint('hello')"
tokens = tokenizer.encode(test_text)
print(f"Тест: '{test_text}'")
print(f"Токены: {tokens.ids}")
print(f"Декод: {tokenizer.decode(tokens.ids)}")
