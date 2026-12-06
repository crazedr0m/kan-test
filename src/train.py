"""
Обучение PyCodeChebyKAN.
Читает конфигурацию из config.yaml в корне проекта.
"""
import torch
from torch.utils.data import Dataset, DataLoader
from tokenizers import Tokenizer
from model import PyCodeChebyKAN
import os
import sys
import yaml

# Загружаем конфиг
CONFIG_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'config.yaml')
with open(CONFIG_PATH, 'r') as f:
    CFG = yaml.safe_load(f)

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), CFG['data']['data_dir'])
CKPT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), CFG['checkpoint']['dir'])

T = CFG['training']
M = CFG['model']
C = CFG['checkpoint']


class CodeDataset(Dataset):
    def __init__(self, text_path, tok_path, seq_len=T['seq_len']):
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
def generate_sample(model, tok, prompt="import torch\nimport torch.nn as nn\n\nclass ", max_new_tokens=80):
    device = next(model.parameters()).device
    model.eval()
    ids = tok.encode(prompt).ids
    x = torch.tensor([ids], dtype=torch.long, device=device)

    for _ in range(max_new_tokens):
        logits, _ = model(x[:, -T['seq_len']:])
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
    print(f"Config: batch={T['batch_size']}, grad_accum={T['grad_accum']}, "
          f"epochs={T['epochs']}, amp={T['amp_dtype']}")
    sys.stdout.flush()

    # Данные
    tok_path = os.path.join(DATA_DIR, CFG['data']['tokenizer'])
    dataset_path = os.path.join(DATA_DIR, CFG['data']['dataset'])
    tok = Tokenizer.from_file(tok_path)
    dataset = CodeDataset(dataset_path, tok_path)

    loader = DataLoader(dataset, batch_size=T['batch_size'], shuffle=True, drop_last=True)

    # Модель
    model = PyCodeChebyKAN(
        vocab_size=M['vocab_size'],
        d_model=M['d_model'],
        n_layers=M['n_layers'],
        n_heads=M['n_heads'],
        degree=M['degree'],
        use_compile=M.get('use_compile', False),
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"Модель: {total_params:,} параметров ({total_params/1e6:.1f}M)")
    sys.stdout.flush()

    # Warm start: загружаем веса из существующего чекпоинта
    resume_ckpt = os.path.join(CKPT_DIR, f"{C['name']}.pt")
    if T.get('resume', False) and os.path.exists(resume_ckpt):
        print(f"Resume: загрузка весов из {resume_ckpt}...")
        sys.stdout.flush()
        state = torch.load(resume_ckpt, map_location='cpu', weights_only=True)
        # Проверка на NaN/Inf
        bad = [k for k, v in state.items() if torch.isnan(v).any() or torch.isinf(v).any()]
        if bad:
            print(f"⚠️  Чекпоинт содержит NaN/Inf в {len(bad)} тензорах — обучение с нуля")
        else:
            missing, unexpected = model.load_state_dict(state, strict=False)
            print(f"✅ Веса загружены ({len(state)} ключей)"
                  + (f", пропущено {len(missing)}" if missing else ""))
        sys.stdout.flush()
    elif T.get('resume', False):
        print(f"Resume включён, но чекпоинт не найден: {resume_ckpt} — обучение с нуля")
        sys.stdout.flush()

    optimizer = torch.optim.AdamW(model.parameters(), lr=T['lr'], weight_decay=T['weight_decay'])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=len(loader) * T['epochs'] // T['grad_accum'], eta_min=T['lr_min']
    )

    optimizer.zero_grad()

    use_amp = T['amp_dtype'] == 'bfloat16'
    amp_dtype = torch.bfloat16 if use_amp else torch.float32

    print(f"Начинаем обучение на {torch.cuda.get_device_name(0)}")
    sys.stdout.flush()

    for epoch in range(T['epochs']):
        for step, (x, y) in enumerate(loader):
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)

            with torch.amp.autocast('cuda', dtype=amp_dtype, enabled=use_amp):
                _, loss = model(x, targets=y)

            (loss / T['grad_accum']).backward()

            if (step + 1) % T['grad_accum'] == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), T['clip_grad_norm'])
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

            if step % 200 == 0:
                current_lr = scheduler.get_last_lr()[0]
                print(f"Эпоха {epoch+1}/{T['epochs']} | Шаг {step}/{len(loader)} | "
                      f"Loss: {loss.item():.4f} | LR: {current_lr:.2e}")
                sys.stdout.flush()

            if step > 0 and step % C['save_every'] == 0:
                generate_sample(model, tok)
                ckpt_path = os.path.join(CKPT_DIR, f"{C['name']}.pt")
                torch.save(model.state_dict(), ckpt_path)
                print(f"  Чекпоинт: {ckpt_path}")
                sys.stdout.flush()

        # Конец эпохи
        ckpt_path = os.path.join(CKPT_DIR, f"{C['name']}_epoch{epoch+1}.pt")
        torch.save(model.state_dict(), ckpt_path)
        print(f"  Чекпоинт эпохи: {ckpt_path}")
        sys.stdout.flush()

    # Финальный чекпоинт
    final_ckpt = os.path.join(CKPT_DIR, f"{C['name']}.pt")
    torch.save(model.state_dict(), final_ckpt)
    print(f"\n✅ Обучение завершено! Финальный чекпоинт: {final_ckpt}")


if __name__ == "__main__":
    main()