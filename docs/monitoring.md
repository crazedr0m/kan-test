# Мониторинг и визуализация

## 📊 KANMonitor

Модуль для отслеживания активностей KAN модели в реальном времени.

### Быстрый старт

```python
from k_monitor import KANMonitor, TrainingMonitor, visualize_kan_formulas

# Создаём монитор
monitor = KANMonitor(model, layer_name="all")

# Визуализируем KAN коэффициенты
visualize_kan_formulas(model)

# Анализируем information flow между циклами
from k_monitor import analyze_cycle_information
analyze_cycle_information(model)
```

### Функции

#### `KANMonitor`

```python
class KANMonitor:
    """
    Мониторинг KAN модели.
    
    Отслеживает:
    - Графики полиномов Чебышева
    - Активность внимания
    - Поток информации между циклами
    """
    
    def __init__(self, model, layer_name="all"):
        ...
    
    def get_kan_formulas(self):
        """Получает формулы для KAN ядер."""
        ...
    
    def plot_kan_polynomials(self, layer_name=None):
        """Рисует графики полиномов Чебышева."""
        ...
    
    def visualize_attention(self):
        """Визуализирует активность внимания."""
        ...
```

#### `TrainingMonitor`

```python
class TrainingMonitor:
    """
    Мониторинг процесса обучения.
    
    Отслеживает:
    - Loss по эпохам
    - Learning rate историю
    """
    
    def __init__(self):
        ...
    
    def record(self, epoch, step, loss, lr):
        """Записывает метрики обучения."""
        ...
    
    def plot_loss(self):
        """Рисует график потери."""
        ...
    
    def plot_lr(self):
        """Рисует график learning rate."""
        ...
```

### Примеры визуализации

#### KAN коэффициенты (heatmap)

```
┌─────────────────────────────────────────────────────────┐
│                   KAN Coefficients Heatmap               │
├─────────────────────────────────────────────────────────┤
│                                                         │
│  Weight matrix: [out_features, in_features × (d+1)]    │
│                                                         │
│  ██░░░░██░░░░██░░░░██░░░░██░░░░██░░░░██░░░░██░░░░     │
│  ░░██░░░░██░░░░██░░░░██░░░░██░░░░██░░░░██░░░░██░░     │
│  ██░░░░██░░░░██░░░░██░░░░██░░░░██░░░░██░░░░██░░░░     │
│  ░░██░░░░██░░░░██░░░░██░░░░██░░░░██░░░░██░░░░██░░     │
│                                                         │
└─────────────────────────────────────────────────────────┘
```

#### Cycle Buffer (information flow)

```
┌─────────────────────────────────────────────────────────┐
│                    Cycle Buffer Activity                 │
├─────────────────────────────────────────────────────────┤
│                                                         │
│  ████████░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░    │
│  ░░░░████████░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░    │
│  ░░░░░░░░████████░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░    │
│  ░░░░░░░░░░░░████████░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░    │
│                                                         │
└─────────────────────────────────────────────────────────┘
  → Information flow through cycles (left → right)
```

### Интеграция с обучением

```python
# В train_and_test.py:
from k_monitor import setup_training_monitor

# Настройка
monitor = setup_training_monitor(model, log_dir="logs")

# Внутри цикла обучения:
for epoch in range(n_epochs):
    for step, (x, y) in enumerate(loader):
        _, loss = model(x, targets=y)
        loss.backward()
        
        # Запись метрик
        if step % 100 == 0:
            monitor['training_monitor'].record(
                epoch=epoch,
                step=step,
                loss=loss,
                lr=optimizer.param_groups[0]['lr']
            )
    
    # Сохранение графиков
    monitor['training_monitor'].plot_loss()
```

### Сохраняемые файлы

| Файл | Описание |
|------|----------|
| `training_metrics.json` | Все метрики в JSON |
| `training_loss.png` | График loss по эпохам |
| `learning_rate_history.png` | График learning rate |
| `kan_coefficients_*.png` | Heatmap KAN весов |
| `kan_formula_*.png` | Формулы KAN |
| `kan_polynomials_*.png` | Графики полиномов |
| `attention_cycle_buffer_*.png` | Cycle buffer активность |
| `cycle_information_*.png` | Information flow |

### Советы по использованию

1. **Для отладки**: используйте `visualize_kan_formulas()` после каждой эпохи
2. **Для сравнения**: сохраняйте метрики в разных файлах
3. **Для production**: используйте `TrainingMonitor` с JSON логами
4. **Для исследования**: анализируйте cycle buffer для разных конфигураций