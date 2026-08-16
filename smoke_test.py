"""Смоук-тест ядра B/C: Linear4D forward, surrogate-gradient, лосс.
Запуск: .venv\\Scripts\\python.exe smoke_test.py
"""
import sys
sys.path.insert(0, 'src')

import torch
import torch.nn as nn

from linear4d import Linear4D
from loss import custom_loss_fn
from config import build_topic_groups

torch.manual_seed(0)

# --- Уровень B: детерминированный forward + loss + backward ---
lin = nn.Linear(2560, 2560)
l4 = Linear4D(lin, 64, 40, 40, bond_dim=64,
              b_threshold=0.5, temperature=1.0, energy_scale=64.0)
x = torch.randn(2, 8, 2560)

out = l4(x, noise_source=None, current_step=0, spike_every=1)
print("B out shape:", tuple(out.shape))
assert out.shape == (2, 8, 2560), "B shape mismatch"

logits = out[:, :4, :]                     # (2, 4, V=2560)
labels = (x[:, :4, :2560].sum(dim=-1).long() % 2560)  # (2, 4) токен-индексы в [0, V)
topic_ids = torch.tensor([0, 1])
e = l4.get_activation()
m = l4.get_mask()
print("energy shape:", tuple(e.shape), "mask shape:", tuple(m.shape))
assert e is not None and m is not None

loss, ce, loc, sep = custom_loss_fn(
    logits, labels, e, m, topic_ids, build_topic_groups(64, 5)
)
print(f"loss={float(loss):.4f} ce={float(ce):.4f} loc={float(loc):.4f} sep={float(sep):.4f}")
loss.backward()
print("B backward OK")

# Проверим, что градиенты дошли до ядер
grad_ok = any(c.grad is not None and c.grad.abs().sum() > 0 for c in l4.cores)
print("B grad reaches cores:", grad_ok)
assert grad_ok

# --- Уровень C: стохастический routing через FakeQRNGSource ---
l4.zero_grad()
from qrng import FakeQRNGSource
qrng_src = FakeQRNGSource(seed=1)
out_c = l4(x, noise_source=qrng_src, current_step=0, spike_every=1)
print("C out shape:", tuple(out_c.shape))
print("mode last:", l4._mode)
assert l4._mode == 'c', "level C should set mode='c'"

loss_c, ce_c, loc_c, sep_c = custom_loss_fn(
    out_c[:, :4, :], labels, l4.get_activation(), l4.get_mask(),
    topic_ids, build_topic_groups(64, 5)
)
loss_c.backward()
print(f"C loss={float(loss_c):.4f}")
print("C backward OK")

# --- Hard mask (хитмапы) ---
out_h = l4(x, noise_source=None, current_step=0, spike_every=1, hard_mask=True)
print("B hard_mask out shape:", tuple(out_h.shape))

# --- Разные topic_size (не обязательно 64) ---
lin2 = nn.Linear(320, 320)
l4b = Linear4D(lin2, 32, 10, 10, bond_dim=16)
x2 = torch.randn(1, 4, 320)
out_b = l4b(x2)
print("Alternate topic_size=32 out:", tuple(out_b.shape))

print("\nALL SMOKE TESTS PASSED")