"""
Мониторинг и визуализация KAN-модели.
Показывает:
- Графики полиномов Чебышева
- Активность внимания
- Поток информации между циклами
- Формулы learned coefficients
"""

import sys
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from torch.utils.hooks import RemovableHandle

# Директория для визуализаций
VIZ_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'outputs', 'viz')
os.makedirs(VIZ_DIR, exist_ok=True)

# Импортируем классы для визуализации
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from model_mc import FastChebyKANLayer, MultiCycleAttention

# ============================================================================
# КЛАСС ДЛЯ МОНИТОРИНГА KAN
# ============================================================================

class KANMonitor:
    """
    Мониторинг KAN-модели.
    
    Отслеживает:
    - Графики полиномов Чебышева
    - Коэффициенты обучаемых ядер
    - Активность внимания
    - Поток информации между циклами
    """
    
    def __init__(self, model, layer_name="all"):
        self.model = model
        self.layer_name = layer_name
        self.history = {
            'inputs': [],
            'outputs': [],
            'kan_polynomials': [],
            'attention_weights': [],
            'cycle_info': [],
        }
        
        # Регистрируем hooks для отслеживания
        self.register_hooks()
    
    def register_hooks(self):
        """Регистрируем hooks для отслеживания активностей."""
        
        # Hook для ChebyKANLayer
        for name, module in self.model.named_modules():
            if isinstance(module, FastChebyKANLayer):
                if self.layer_name == "all" or self.layer_name in name:
                    handle = module.weight.register_forward_hook(self.on_kan_weight_update)
                    self.kan_hooks.append(handle)
        
        # Hook для внимания
        for name, module in self.model.named_modules():
            if isinstance(module, MultiCycleAttention):
                if self.layer_name == "all" or self.layer_name in name:
                    handle = module.register_forward_hook(self.on_attention)
                    self.attn_hooks.append(handle)
    
    def on_kan_weight_update(self, module, input, output):
        """Записывает активность KAN слоя."""
        if self.layer_name == "all" or self.layer_name in module.name:
            self.history['kan_polynomials'].append({
                'module': module.name,
                'input': input.detach().cpu().numpy() if isinstance(input, torch.Tensor) else input,
                'output': output.detach().cpu().numpy() if isinstance(output, torch.Tensor) else output,
            })
    
    def on_attention(self, module, input, output):
        """Записывает активность attention."""
        if self.layer_name == "all" or self.layer_name in module.name:
            self.history['attention_weights'].append({
                'module': module.name,
                'input': input.detach().cpu().numpy() if isinstance(input, torch.Tensor) else input,
            })
    
    def get_kan_formulas(self):
        """
        Получает формулы для KAN ядер.
        
        Возвращает:
        - Полиномы Чебышева для каждого ядра
        - Коэффициенты в виде формул
        """
        formulas = {}
        
        for name, module in self.model.named_modules():
            if isinstance(module, FastChebyKANLayer):
                weight = module.weight.detach().cpu().numpy()
                in_features = module.in_features
                out_features = module.out_features
                degree = module.degree
                
                # Полиномы Чебышева
                T = [1, np.arange(in_features)]  # T0 = 1, T1 = x
                
                # T2 = 2*x*T1 - T0
                for i in range(2, degree + 1):
                    Ti = 2 * np.array(T[-1]) * T[-1] - T[-2]  # Упрощённо
                    T.append(Ti)
                
                # Формула для output
                formula = {
                    'module': name,
                    'degree': degree,
                    'polynomials': T,
                    'weights': weight,
                    'formula': f"y = Σ w_i * T_i(x) где T_i - полином Чебышева степени {degree}"
                }
                formulas[name] = formula
        
        return formulas
    
    def plot_kan_polynomials(self, layer_name=None):
        """
        Рисует графики полиномов Чебышева для заданного слоя.
        
        Args:
            layer_name: имя слоя или None для всех
        """
        if layer_name is None:
            layer_name = "blocks.0.attn.q_kan"
        
        for name, module in self.model.named_modules():
            if isinstance(module, FastChebyKANLayer) and layer_name in name:
                weight = module.weight.detach().cpu().numpy()
                in_features = module.in_features
                out_features = module.out_features
                degree = module.degree
                
                # Создаём график
                fig, axes = plt.subplots(out_features, 1, figsize=(10, 3*out_features))
                
                x = np.linspace(-3, 3, 100)
                
                for out_idx in range(out_features):
                    w_row = weight[out_idx]
                    
                    # Восстанавливаем полиномы
                    cheby = [np.ones((1, in_features)), np.arange(in_features)]
                    for i in range(2, degree + 1):
                        cheby.append(2 * cheby[-1] * x - cheby[-2])
                    
                    cheby_flat = np.concatenate(cheby, axis=0)
                    y = cheby_flat @ w_row
                    
                    if out_idx == 0:
                        axes[out_idx].plot(x, y)
                    axes[out_idx].set_title(f"Output {out_idx}")
                    axes[out_idx].set_xlabel("x")
                    axes[out_idx].set_ylabel("y")
                    axes[out_idx].grid(True)
                
                plt.tight_layout()
                plt.savefig(os.path.join(VIZ_DIR, f"kan_polynomials_{layer_name}.png"))
                plt.close()
                print(f"Saved: kan_polynomials_{layer_name}.png")
                return
    
    def visualize_attention(self):
        """Визуализирует активность внимания."""
        for name, module in self.model.named_modules():
            if isinstance(module, MultiCycleAttention):
                print(f"Attention module: {name}")
                print(f"  n_cycles: {module.n_cycles}")
                print(f"  head_dim: {module.head_dim}")
                print(f"  cycle_buffer shape: {module.cycle_buffer.shape}")
                
                # Визуализация cycle buffer
                buf = module.cycle_buffer.detach().cpu().numpy()
                if len(buf) > 0:
                    plt.figure(figsize=(10, 4))
                    plt.imshow(buf, cmap='viridis', aspect='auto')
                    plt.colorbar(label="Value")
                    plt.title("Cycle Buffer")
                    plt.xlabel("Position")
                    plt.ylabel("Feature")
                    plt.savefig(os.path.join(VIZ_DIR, f"attention_cycle_buffer_{name}.png"))
                    plt.close()
                    print(f"Saved: attention_cycle_buffer_{name}.png")


# ============================================================================
# МОНИТОРИНГ ОБУЧЕНИЯ
# ============================================================================

class TrainingMonitor:
    """Мониторинг процесса обучения."""
    
    def __init__(self):
        self.epoch_losses = []
        self.step_losses = []
        self.learning_rate_history = []
    
    def record(self, epoch, step, loss, lr):
        """Записывает метрики обучения."""
        self.epoch_losses.append({
            'epoch': epoch,
            'step': step,
            'loss': loss.item(),
            'lr': lr,
        })
        self.step_losses.append(loss.item())
        self.learning_rate_history.append(lr)
        
        # Сохраняем в файл
        self.save_metrics()
    
    def save_metrics(self):
        """Сохраняет метрики в файл."""
        import json
        
        metrics = {
            'epoch_losses': self.epoch_losses,
            'step_losses': self.step_losses,
            'learning_rate_history': self.learning_rate_history,
        }
        
        with open('training_metrics.json', 'w') as f:
            json.dump(metrics, f, indent=2)
        
        print(f"Saved training metrics to training_metrics.json")
    
    def plot_loss(self):
        """Рисует график потери."""
        if not self.epoch_losses:
            return
        
        fig, ax = plt.subplots(figsize=(10, 6))
        
        epochs = [e['epoch'] for e in self.epoch_losses]
        losses = [e['loss'] for e in self.epoch_losses]
        
        ax.plot(epochs, losses, label='Loss', color='blue')
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Loss')
        ax.set_title('Training Loss')
        ax.grid(True)
        
        plt.savefig(os.path.join(VIZ_DIR, 'training_loss.png'))
        plt.close()
        
        print("Saved training_loss.png")
    
    def plot_lr(self):
        """Рисует график learning rate."""
        if not self.learning_rate_history:
            return
        
        steps = range(len(self.learning_rate_history))
        lrs = self.learning_rate_history
        
        fig, ax = plt.subplots(figsize=(10, 6))
        
        ax.plot(steps, lrs, label='Learning Rate', color='red')
        ax.set_xlabel('Step')
        ax.set_ylabel('Learning Rate')
        ax.set_title('Learning Rate History')
        ax.grid(True)
        
        plt.savefig(os.path.join(VIZ_DIR, 'learning_rate_history.png'))
        plt.close()
        
        print("Saved learning_rate_history.png")


# ============================================================================
# Визуализация learned coefficients (формулы)
# ============================================================================

def visualize_kan_coefficients(model, layer_name=None):
    """
    Визуализирует learned coefficients KAN ядер.
    
    Показывает:
    - Коэффициенты полиномов Чебышева
    - Формулы learned weights
    """
    import matplotlib.pyplot as plt
    import numpy as np
    
    for name, module in model.named_modules():
        if isinstance(module, FastChebyKANLayer):
            if layer_name is not None and layer_name not in name:
                continue
            
            weight = module.weight.detach().cpu().numpy()
            in_features = module.in_features
            out_features = module.out_features
            degree = module.degree
            
            # Создаём heatmap
            fig, axes = plt.subplots(1, 2, figsize=(12, 4))
            
            # Heatmap коэффициентов
            im = axes[0].imshow(weight, cmap='viridis', aspect='auto')
            axes[0].set_title(f"{name}\nDegree={degree}, d_in={in_features}, d_out={out_features}")
            axes[0].set_xlabel(f"Features × (Degree + 1) = {in_features * (degree + 1)}")
            axes[0].set_ylabel("Output features")
            plt.colorbar(im, ax=axes[0])
            
            # Формула
            formula_text = "y = sum(w_i * T_i(x)) where T_i are Chebyshev polynomials\n"
            formula_text += f"Degree: {degree}, d_in: {in_features}, d_out: {out_features}\n\n"
            formula_text += "Learned weights:\n"
            for out_idx in range(min(out_features, 3)):
                w_values = weight[out_idx]
                formula_text += f"  w[{out_idx}] = {w_values[:5]} (shape: {w_values.shape})\n"
            
            axes[1].set_text(formula_text)
            axes[1].set_title("KAN Formula")
            axes[1].grid(True)
            
            plt.tight_layout()
            plt.savefig(os.path.join(VIZ_DIR, f"kan_coefficients_{name}.png"))
            plt.close()
            
            print(f"Saved: kan_coefficients_{name}.png")


# ============================================================================
# Анализ информации между циклами
# ============================================================================

def analyze_cycle_information(model, module_name=None):
    """
    Анализирует поток информации между циклами.
    
    Показывает:
    - Как информация передаётся между циклами
    - Активность cycle buffer
    """
    import matplotlib.pyplot as plt
    import numpy as np
    
    for name, module in model.named_modules():
        if isinstance(module, MultiCycleAttention):
            if module_name is not None and module_name not in name:
                continue
            
            buf = module.cycle_buffer.detach().cpu().numpy()
            
            if buf.size == 0:
                print(f"No data for {name}")
                continue
            
            # Визуализация
            fig, axes = plt.subplots(2, 2, figsize=(12, 8))
            
            # 1. Heatmap cycle buffer
            axes[0, 0].imshow(buf, cmap='viridis', aspect='auto')
            axes[0, 0].set_title("Cycle Buffer")
            axes[0, 0].set_xlabel("Position")
            axes[0, 0].set_ylabel("Feature")
            
            # 2. Mean по features
            axes[0, 1].plot(range(len(buf[0])), buf[0, :], marker='o')
            axes[0, 1].set_title("Mean Activity")
            axes[0, 1].set_xlabel("Position")
            axes[0, 1].set_ylabel("Value")
            
            # 3. Distribution
            axes[1, 0].hist(buf.flatten(), bins=30, alpha=0.7)
            axes[1, 0].set_title("Distribution")
            axes[1, 0].set_xlabel("Value")
            axes[1, 0].set_ylabel("Count")
            
            # 4. Information flow
            flow = np.diff(np.mean(buf, axis=1))
            axes[1, 1].plot(range(len(flow)), flow, marker='o')
            axes[1, 1].set_title("Information Flow (diff)")
            axes[1, 1].set_xlabel("Position")
            axes[1, 1].set_ylabel("Change")
            
            plt.tight_layout()
            plt.savefig(os.path.join(VIZ_DIR, f"cycle_information_{name}.png"))
            plt.close()
            
            print(f"Saved: cycle_information_{name}.png")


# ============================================================================
# МОНИТОРИНГ ДЛЯ ОБУЧЕНИЯ
# ============================================================================

def setup_training_monitor(model, log_dir="logs"):
    """
    Настраивает мониторинг для обучения.
    
    Создаёт:
    - KANMonitor для отслеживания активностей
    - TrainingMonitor для метрик обучения
    """
    import os
    import json
    
    # Создаём директории
    os.makedirs(log_dir, exist_ok=True)
    os.makedirs(f"{log_dir}/plots", exist_ok=True)
    
    # Создаём мониторы
    kan_monitor = KANMonitor(model, layer_name="all")
    training_monitor = TrainingMonitor()
    
    # Сохраняем ссылки
    return {
        'kan_monitor': kan_monitor,
        'training_monitor': training_monitor,
        'log_dir': log_dir,
    }


# ============================================================================
# Визуализация формул KAN
# ============================================================================

def visualize_kan_formulas(model):
    """
    Визуализирует все формулы KAN ядер.
    
    Показывает:
    - Полиномы Чебышева для каждого ядра
    - Learned коэффициенты
    - Формулы в математическом виде
    """
    import matplotlib.pyplot as plt
    import numpy as np
    
    for name, module in model.named_modules():
        if isinstance(module, FastChebyKANLayer):
            weight = module.weight.detach().cpu().numpy()
            in_features = module.in_features
            out_features = module.out_features
            degree = module.degree
            
            # Создаём LaTeX формулу
            formula_latex = r"""
            y = \sum_{i=0}^{degree} w_i \cdot T_i(x)
            
            где:
            T_0(x) = 1
            T_1(x) = x
            T_i(x) = 2x \cdot T_{i-1}(x) - T_{i-2}(x)  (для i > 1)
            
            Learned weights:
            """
            
            # Добавляем weights
            for out_idx in range(min(out_features, 3)):
                w_values = weight[out_idx]
                formula_latex += f"\nw_{{out_{out_idx}}} = [ {', '.join([f'\\approx {w:.4f}' for w in w_values[:10]])} ... ]\n"
            
            # Сохраняем формулу
            fig, ax = plt.subplots(figsize=(10, 6))
            ax.text(0.5, 0.5, formula_latex, transform=ax.transAxes, fontsize=12,
                    verticalalignment='center', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
            ax.set_title(f"KAN Formula: {name}")
            ax.axis('off')
            plt.tight_layout()
            plt.savefig(os.path.join(VIZ_DIR, f"kan_formula_{name}.png"))
            plt.close()
            
            print(f"Saved: kan_formula_{name}.png")


# ============================================================================
# MAIN
# ============================================================================

if __name__ == "__main__":
    print("KAN Мониторинг и визуализация (122M)")
    print("=" * 50)

    sys.path.insert(0, 'src')
    from model_mc import PyCodeChebyKAN, FastChebyKANLayer, MultiCycleAttention

    model = PyCodeChebyKAN(
        vocab_size=8192,
        d_model=512,
        n_layers=12,
        n_heads=8,
        degree=3,
        n_cycles=3,
    )

    total = sum(p.numel() for p in model.parameters())
    print(f"✓ Model: {total:,} params ({total/1e6:.1f}M)")

    # Загружаем веса
    if torch.cuda.is_available():
        model = model.to('cuda')
        try:
            weights = torch.load('checkpoints/cheby_pycode_1050ti.pt',
                               map_location='cpu', weights_only=True)
            model.load_state_dict(weights, strict=False)
            print(f"✓ Weights loaded ({len(weights.keys())} keys)")
        except FileNotFoundError:
            print("⚠ No checkpoint found, using random weights")
    else:
        print("Using random weights for testing")

    # Мониторинг
    monitor = KANMonitor(model)
    formulas = monitor.get_kan_formulas()
    for name, formula in list(formulas.items())[:5]:  # первые 5
        print(f"  KAN layer: {name}")
        print(f"    Degree: {formula['degree']}")
        print(f"    d_in: {formula['in_features']}, d_out: {formula['out_features']}")

    # Визуализация
    monitor.plot_kan_polynomials()
    monitor.visualize_attention()

    # Визуализация коэффициентов
    visualize_kan_coefficients(model)
    analyze_cycle_information(model)
    visualize_kan_formulas(model)

    print(f"\nВсе визуализации сохранены в {VIZ_DIR}")
    
