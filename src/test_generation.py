"""
Тестирование Multi-Cycle attention после обучения.
Загружает чекпоинт и тестирует на GPU.
"""
import sys
sys.path.insert(0, 'src')
import os
os.environ["TRITON_DEFAULT_FP_FUSION"] = "1"
import torch
from model_final_fixed import PyCodeChebyKAN
from model import PyCodeChebyKAN as PyCodeChebyKANBase
from tokenizers import Tokenizer
import time

def test_multi_cycle(checkpoint_path='checkpoints/cheby_pycode_1050ti.pt'):
    print("=" * 60)
    print("ТЕСТИРОВАНИЕ MULTI-CYCLE ATTENTION")
    print("=" * 60)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    
    # Загружаем чекпоинт
    print("\n1. Загрузка чекпоинта...")
    weights = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
    
    # Проверяем на NaN
    nan_keys = [k for k, v in weights.items() if torch.isnan(v).any()]
    if nan_keys:
        print(f"❌ Чекпоинт испорчен! NaN в {len(nan_keys)} слоях")
        return False
    
    print(f"✅ Чекпоинт загружен! {len(weights.keys())} ключей")
    
    # Создаём multi-cycle модель
    print("\n2. Создание multi-cycle модели...")
    model_mc = PyCodeChebyKAN(
        vocab_size=4096,
        d_model=256,
        n_layers=6,
        n_heads=4,
        degree=3,
        n_cycles=3  # 3 цикла!
    )
    
    # Загружаем веса
    model_mc.load_state_dict(weights, strict=False)
    model_mc = model_mc.to(device)
    model_mc.eval()
    
    print(f"✅ Multi-cycle model создана!")
    print(f"   n_cycles: {model_mc.n_cycles}")
    print(f"   Параметров: {sum(p.numel() for p in model_mc.parameters()):,}")
    print(f"   VRAM: {torch.cuda.memory_allocated() / 1024 / 1024:.1f} MB")
    
    # Тест генерации
    print("\n3. Тест генерации...")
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
        
        # Замер времени
        torch.cuda.synchronize()
        start = time.time()
        
        with torch.no_grad():
            for _ in range(50):
                logits, _ = model_mc(x[:, -384:])
                next_token = torch.argmax(logits[:, -1:, :], dim=-1)  # [1, 1]
                x = torch.cat([x, next_token], dim=1)
        
        torch.cuda.synchronize()
        elapsed = time.time() - start
        
        result = tok.decode(x[0].tolist())
        print(f"   Результат: {result[:200]}...")
        print(f"   Время: {elapsed:.2f} сек ({50/elapsed:.1f} tok/s)")
    
    # Сравнение с базовой моделью
    print("\n4. Сравнение с базовой моделью...")
    model_base = PyCodeChebyKANBase(
        vocab_size=4096,
        d_model=256,
        n_layers=6,
        n_heads=4,
        degree=3
    )
    model_base.load_state_dict(weights)
    model_base = model_base.to(device)
    model_base.eval()
    
    prompt = "import torch\nimport torch.nn as nn\n\nclass "
    ids = tok.encode(prompt).ids
    
    # Замер для multi-cycle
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
    
    # Замер для base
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
    
    print(f"\n   Базовая модель: {50/elapsed_base:.1f} tok/s")
    print(f"   Multi-cycle:    {50/elapsed_mc:.1f} tok/s")
    print(f"   Разница:        {(50/elapsed_mc)/(50/elapsed_base):.2f}x")
    
    # Сравнение качества
    result_mc = tok.decode(x_mc[0].tolist())
    result_base = tok.decode(x_base[0].tolist())
    print(f"\n   Base:  {result_base[:100]}...")
    print(f"   MC:    {result_mc[:100]}...")
    
    print("\n" + "=" * 60)
    print("ТЕСТИРОВАНИЕ ЗАВЕРШЕНО!")
    print("=" * 60)
    
    return True

if __name__ == "__main__":
    test_multi_cycle()