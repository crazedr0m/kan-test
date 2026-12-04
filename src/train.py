"""
Обучение PyCodeChebyKAN (d_model=512, n_layers=12, n_heads=8, vocab=8192).
"""
import torch
from torch.utils.data import Dataset, DataLoader
from tokenizers import Tokenizer
from model import PyCodeChebyKAN
import os
import sys

# Конфигурация
os.environ["TRITON_DEFAULT_FP_FUSION"] = "1"
DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data')
CKPT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'checkpoints')

SEQ_LEN = 384
BATCH_SIZE = 2          # 2 — оптимально для 12 GB VRAM
GRAD_ACCUM = 8          # Effective batch = 16
EPOCHS = 10
LR = 3e-4
WEIGHT_DECAY = 0.05


class CodeDataset(Dataset):
    def __init__(self, text_path, tok_path, seq_len=SEQ_LEN):
        tok = Tokenizer.from_file(tok_path)
        with open(text_path, "r", encoding="utf-8") as f:
            text = f.read()
        print("Токенизация датасета...")
        sys.stdout.flush()
        ids = tok.encode(text).ids
        n_chunks = len(ids) // (seq_len + 1)
        self.data = torch.tensor(ids[:n_chunks * (seq_len + 1)], dtype=torch.long).view(n_chunks, seq_len + 1)
        print(f"Всего обучающих блоков: {len(self.data)}")
        sys.stdout.flush()

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        chunk = self.data[idx]
        return chunk[:-1], chunk[1:]


@torch.no_grad()
def generate_sample(model, tok, prompt="import torch\nimport torch.nn as nn\n\nclass ", max_new_tokens=80, device="cuda"):
    model.eval()
    ids = tok.encode(prompt).ids
    x = torch.tensor([ids], dtype=torch.long, device=device)

    for _ in range(max_new_tokens):
        logits, _ = model(x[:, -SEQ_LEN:])
        next_token = torch.argmax(logits[:, -1, :], dim=-1, keepdim=True)
        x = torch.cat([x, next_token], dim=1)

    print("\n--- Пример генерации ---")
    print(tok.decode(x[0].tolist()))
    print("-------------------------\n")
    sys.stdout.flush()
    model.train()


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    sys.stdout.flush()

    tok = Tokenizer.from_file(os.path.join(DATA_DIR, "py_kan_tok.json"))
    dataset = CodeDataset(os.path.join(DATA_DIR, "ml_dataset.txt"), os.path.join(DATA_DIR, "py_kan_tok.json"))

    # Без num_workers (избегаем deadlock'ов)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, drop_last=True)

    # Модель: d_model=512, n_layers=12, n_heads=8, vocab=8192
    model = PyCodeChebyKAN(vocab_size=8192, d_model=512, n_layers=12, n_heads=8, degree=3).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"Модель создана: {total_params:,} параметров ({total_params/1e6:.1f}M)")
    sys.stdout.flush()

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=len(loader) * EPOCHS // GRAD_ACCUM, eta_min=1e-5
    )

    optimizer.zero_grad()

    print(f"Начинаем обучение на {torch.cuda.get_device_name(0)}")
    print(f"Batch: {BATCH_SIZE}, Grad Accum: {GRAD_ACCUM}, Epochs: {EPOCHS}")
    sys.stdout.flush()

    for epoch in range(EPOCHS):
        for step, (x, y) in enumerate(loader):
            x, y = x.to(device), y.to(device)

            # fp32 (без autocast — KAN слои стабильнее)
            _, loss = model(x, targets=y)

            (loss / GRAD_ACCUM).backward()

            if (step + 1) % GRAD_ACCUM == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

            if step % 200 == 0:
                current_lr = scheduler.get_last_lr()[0]
                print(f"Эпоха {epoch+1}/{EPOCHS} | Шаг {step}/{len(loader)} | "
                      f"Loss: {loss.item():.4f} | LR: {current_lr:.2e}")
                sys.stdout.flush()

            if step > 0 and step % 1000 == 0:
                generate_sample(model, tok, device=device)
                ckpt_path = os.path.join(CKPT_DIR, "cheby_pycode_1050ti.pt")
                torch.save(model.state_dict(), ckpt_path)
                print(f"  Чекпоинт сохранён: {ckpt_path}")
                sys.stdout.flush()

        # Сохраняем в конце эпохи
        ckpt_path = os.path.join(CKPT_DIR, f"cheby_pycode_1050ti_epoch{epoch+1}.pt")
        torch.save(model.state_dict(), ckpt_path)
        print(f"  Чекпоинт эпохи: {ckpt_path}")
        sys.stdout.flush()

    # Финальный чекпоинт
    final_ckpt = os.path.join(CKPT_DIR, "cheby_pycode_1050ti.pt")
    torch.save(model.state_dict(), final_ckpt)
    print(f"\n✅ Обучение завершено! Финальный чекпоинт: {final_ckpt}")


if __name__ == "__main__":
    main()