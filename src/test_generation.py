"""
Тестирование Multi-Cycle attention после обучения.
Загружает чекпоинт 122M и тестирует генерацию.
"""
import sys
sys.path.insert(0, 'src')
import os
os.environ["TRITON_DEFAULT_FP_FUSION"] = "1"
import torch
from model_mc import PyCodeChebyKAN as PyCodeChebyKAN_MC
from model import PyCodeChebyKAN as PyCodeChebyKAN_Base
from tokenizers import Tokenizer
import time


def test_multi_cycle(checkpoint_path='checkpoints/cheby_pycode_1050ti.pt'):
    print("=" * 60)
    print("ТЕСТИРОВАНИЕ MULTI-CYCLE (122M)")
    print("=" * 60)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    # Загружаем чекпоинт
    print("\n1. Загрузка чекпоинта...")
    weights = torch.load(checkpoint_path, map_location='cpu', weights_only=True)

    nan_keys = [k for k, v in weights.items() if torch.isnan(v).any()]
    if nan_keys:
        print(f"❌ NaN в {len(nan_keys)} слоях: {nan_keys[:5]}")
        return False
    print(f"✅ Чекпоинт: {len(weights.keys())} ключей, без NaN")

    # Multi-cycle модель
    print("\n2. Multi-cycle модель (d_model=512, 12 слоёв)...")
    model_mc = PyCodeChebyKAN_MC(
        vocab_size=8192,
        d_model=512,
        n_layers=12,
        n_heads=8,
        degree=3,
        n_cycles=3,
    )

    missing, unexpected = model_mc.load_state_dict(weights, strict=False)
    print(f"   Загружено: {len(weights) - len(unexpected)}/{len(weights)} ключей")
    if missing:
        print(f"   Пропущено (multi-cycle слои): {len(missing)}")
    if unexpected:
        print(f"   Лишние (не загружены): {len(unexpected)}")

    model_mc = model_mc.to(device)
    model_mc.eval()

    total = sum(p.numel() for p in model_mc.parameters())
    vram = torch.cuda.memory_allocated() / 1024 / 1024
    print(f"✅ Multi-cycle: {total/1e6:.1f}M params, {vram:.0f} MB VRAM")

    # Базовая модель (для сравнения)
    print("\n3. Базовая модель...")
    model_base = PyCodeChebyKAN_Base(
        vocab_size=8192,
        d_model=512,
        n_layers=12,
        n_heads=8,
        degree=3,
    )
    model_base.load_state_dict(weights, strict=False)
    model_base = model_base.to(device)
    model_base.eval()
    print(f"✅ Baseline: {sum(p.numel() for p in model_base.parameters())/1e6:.1f}M params")

    # Тест генерации
    print("\n4. Генерация...")
    tok = Tokenizer.from_file('data/py_kan_tok.json')

    prompts = [
        "import torch\nimport torch.nn as nn\n\nclass ",
        "def fibonacci(n):\n    if n <= 1:\n        return n\n    return ",
        "class DataLoader:\n    def __init__(self):\n        self.data = ",
    ]

    for i, prompt in enumerate(prompts):
        print(f"\n   --- Промпт {i+1} ---")
        print(f"   Prompt: {prompt.strip()[:60]}...")

        ids = tok.encode(prompt).ids
        x = torch.tensor([ids], dtype=torch.long, device=device)

        torch.cuda.synchronize()
        start = time.time()

        with torch.no_grad():
            for _ in range(50):
                logits, _ = model_mc(x[:, -384:])
                next_token = torch.argmax(logits[:, -1:, :], dim=-1)
                x = torch.cat([x, next_token], dim=1)

        torch.cuda.synchronize()
        elapsed = time.time() - start

        result = tok.decode(x[0].tolist())
        print(f"   Результат: {result[:200]}...")
        print(f"   Время: {elapsed:.2f} сек ({50/elapsed:.1f} tok/s)")

    # Сравнение скорости: MC vs Base
    print("\n5. Сравнение скорости MC vs Base...")
    prompt = "import torch\nimport torch.nn as nn\n\nclass "
    ids = tok.encode(prompt).ids

    # MC
    x_mc = torch.tensor([ids], dtype=torch.long, device=device)
    torch.cuda.synchronize()
    start_mc = time.time()
    with torch.no_grad():
        for _ in range(50):
            logits, _ = model_mc(x_mc[:, -384:])
            next_token = torch.argmax(logits[:, -1:, :], dim=-1)
            x_mc = torch.cat([x_mc, next_token], dim=1)
    torch.cuda.synchronize()
    elapsed_mc = time.time() - start_mc

    # Base
    x_base = torch.tensor([ids], dtype=torch.long, device=device)
    torch.cuda.synchronize()
    start_base = time.time()
    with torch.no_grad():
        for _ in range(50):
            logits, _ = model_base(x_base[:, -384:])
            next_token = torch.argmax(logits[:, -1:, :], dim=-1)
            x_base = torch.cat([x_base, next_token], dim=1)
    torch.cuda.synchronize()
    elapsed_base = time.time() - start_base

    print(f"\n   Базовая модель:  {50/elapsed_base:.1f} tok/s")
    print(f"   Multi-cycle:     {50/elapsed_mc:.1f} tok/s")
    print(f"   Отношение:       {(50/elapsed_mc)/(50/elapsed_base):.2f}x")

    # Сравнение качества
    result_mc = tok.decode(x_mc[0].tolist())
    result_base = tok.decode(x_base[0].tolist())
    print(f"\n   Base: {result_base[:120]}...")
    print(f"   MC:   {result_mc[:120]}...")

    print("\n" + "=" * 60)
    print("ТЕСТИРОВАНИЕ ЗАВЕРШЕНО!")
    print("=" * 60)
    return True


if __name__ == "__main__":
    test_multi_cycle()