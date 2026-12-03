import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

def train_loop(model, dataloader, epochs: int = 3, grad_accum_steps: int = 8, max_lr: float = 3e-4):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.train()

    # Не применяем weight_decay к нормализации и эмбеддингам
    optimizer = AdamW(model.parameters(), lr=max_lr, betas=(0.9, 0.95), weight_decay=0.05)
    total_steps = (len(dataloader) // grad_accum_steps) * epochs
    scheduler = CosineAnnealingLR(optimizer, T_max=total_steps, eta_min=1e-5)

    # Используем bfloat16 (для RTX 30xx/40xx) — исключает переполнение градиентов полиномов
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    scaler = torch.amp.GradScaler('cuda', enabled=(dtype == torch.float16))

    optimizer.zero_grad()
    for epoch in range(epochs):
        for step, (x, y) in enumerate(dataloader):
            x, y = x.to(device), y.to(device)

            with torch.amp.autocast('cuda', dtype=dtype):
                _, loss = model(x, targets=y)
                loss = loss / grad_accum_steps

            scaler.scale(loss).backward()

            if (step + 1) % grad_accum_steps == 0:
                scaler.unscale_(optimizer)
                # Обязательная обрезка градиентов для стабильности полиномов Чебышева
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
                scheduler.step()

            if step % 100 == 0:
                print(f"Epoch {epoch+1} | Step {step} | Loss: {loss.item() * grad_accum_steps:.4f}")
