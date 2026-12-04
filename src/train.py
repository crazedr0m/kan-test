import torch
from torch.utils.data import Dataset, DataLoader
from tokenizers import Tokenizer
from model import PyCodeChebyKAN  # Базовая рабочая модель

class CodeDataset(Dataset):
    def __init__(self, text_path, tok_path, seq_len=384):
        tok = Tokenizer.from_file(tok_path)
        with open(text_path, "r", encoding="utf-8") as f:
            text = f.read()
        print("Токенизация датасета...")
        ids = tok.encode(text).ids
        n_chunks = len(ids) // (seq_len + 1)
        self.data = torch.tensor(ids[:n_chunks * (seq_len + 1)], dtype=torch.long).view(n_chunks, seq_len + 1)
        print(f"Всего обучающих блоков: {len(self.data)}")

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
        logits, _ = model(x[:, -384:])
        next_token = torch.argmax(logits[:, -1, :], dim=-1, keepdim=True)
        x = torch.cat([x, next_token], dim=1)

    print("\n--- Пример генерации ---")
    print(tok.decode(x[0].tolist()))
    print("-------------------------\n")
    model.train()

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = Tokenizer.from_file("data/py_kan_tok.json")
    dataset = CodeDataset("data/ml_dataset.txt", "data/py_kan_tok.json", seq_len=384)

    # batch_size=1 для RTX 3060 (12GB VRAM)
    loader = DataLoader(dataset, batch_size=1, shuffle=True, drop_last=True)

    # Базовая модель (без fp16, без CUDA kernels)
    model = PyCodeChebyKAN(vocab_size=4096, d_model=256, n_layers=6, n_heads=4, degree=3).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=4e-4, weight_decay=0.05)

    grad_accum = 8
    optimizer.zero_grad()

    print("Начинаем обучение на", torch.cuda.get_device_name(0))
    for epoch in range(3):  # 3 эпохи для начала
        for step, (x, y) in enumerate(loader):
            x, y = x.to(device), y.to(device)
            _, loss = model(x, targets=y)
            (loss / grad_accum).backward()

            if (step + 1) % grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad()

            if step % 200 == 0:
                print(f"Эпоха {epoch+1} | Шаг {step}/{len(loader)} | Loss: {loss.item():.4f}")

            if step > 0 and step % 500 == 0:
                generate_sample(model, tok, device=device)
                torch.save(model.state_dict(), "checkpoints/cheby_pycode_1050ti.pt")

if __name__ == "__main__":
    main()