"""
Сборка BPE токенизатора для Python кода.
Vocab: 8192 токенов, ByteLevel (сохраняет отступы).
"""
from tokenizers import Tokenizer, models, pre_tokenizers, trainers, decoders
import os

os.environ["TRITON_DEFAULT_FP_FUSION"] = "1"
DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data')

def build_tokenizer(vocab_size=8192):
    tokenizer = Tokenizer(models.BPE(unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()

    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=["<pad>", "<unk>", "<bos>", "<eos>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet()
    )

    dataset_path = os.path.join(DATA_DIR, "ml_dataset.txt")
    output_path = os.path.join(DATA_DIR, "py_kan_tok.json")

    tokenizer.train([dataset_path], trainer)
    tokenizer.save(output_path)
    print(f"✅ Токенизатор создан! Vocab: {tokenizer.get_vocab_size()} токенов")
    print(f"   Сохранён: {output_path}")

    # Проверка
    test_text = "import torch\nimport numpy as np\nprint('hello')"
    tokens = tokenizer.encode(test_text)
    print(f"   Тест: '{test_text}'")
    print(f"   Токены: {tokens.ids[:20]}...")
    print(f"   Декод: {tokenizer.decode(tokens.ids)}")

if __name__ == "__main__":
    build_tokenizer()
