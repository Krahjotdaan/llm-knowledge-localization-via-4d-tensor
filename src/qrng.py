"""Квантовый генератор случайных чисел (КГСЧ) — источник битов для стохастического routing.

Перенос из SNN-проекта пользователя:
  - BufferedQRNGSource: зацикленный GPU-буфер битов из .npy файла
  - (arx_extract из qrng_util модуля проекта фотоэффект-КГСЧ)
"""
import numpy as np
import torch
from pathlib import Path


class BufferedQRNGSource:
    """Зацикленный буфер битов из .npy файла (как в SNN-проекте).

    sample(shape) возвращает тензор [-0.5, +0.5] (биты 0/1 сдвинуты на -0.5),
    как в оригинале: bits = np.load(...) - 0.5.
    В Linear4D будем использовать + 0.5 для получения [0,1].
    """
    def __init__(self, filepath, device='cpu'):
        self.bits = torch.from_numpy(
            np.load(filepath).astype(np.float32)
        ).to(device) - 0.5
        self.total = len(self.bits)
        self.idx = 0
        self.device = device
        print(f"BufferedQRNGSource: {self.total:,} bits from {filepath}")

    def sample(self, shape, device=None):
        device = device or self.device
        n = 1
        for s in shape:
            n *= s
        if self.idx + n > self.total:
            self.idx = 0  # зацикливание буфера
        chunk = self.bits[self.idx:self.idx + n]
        self.idx += n
        if chunk.device != device:
            chunk = chunk.to(device)
        return chunk.reshape(shape)

    def reset(self):
        self.idx = 0


class FakeQRNGSource:
    """Заглушка на torch.rand — для отладки, когда нет файла с битами КГСЧ."""
    def __init__(self, seed=0, device='cpu'):
        self.g = torch.Generator(device='cpu').manual_seed(seed)
        self.device = device
        print("FakeQRNGSource: using torch.rand (debug, NOT true quantum entropy)")

    def sample(self, shape, device=None):
        device = device or self.device
        return torch.rand(shape, generator=self.g, device='cpu').to(device) - 0.5

    def reset(self):
        pass


def load_qrng_source(filepath, device='cpu', use_fake=False, seed=0):
    """Создаёт источник битов. Если файла нет и use_fake=True — фейковый (для отладки)."""
    p = Path(filepath)
    if p.exists():
        return BufferedQRNGSource(str(p), device=device)
    if use_fake:
        return FakeQRNGSource(seed=seed, device=device)
    raise FileNotFoundError(
        f"QRNG bits file not found: {filepath}. Соберите биты КГСЧ (collect.py + arx_extract) "
        f"или укажите use_fake=True для отладки."
    )


# --- Примечание про arx_extract ---
# В SNN-проекте биты собирались так:
#   from qrng_util.collect import collect
#   from qrng_util.extract import arx_extract
#   collect(samples=..., filename=RAW_FILE)
#   raw = load_data_bin(RAW_FILE)
#   bits = arx_extract(raw, target_bits=50_000_000, compression_ratio=2)
#   np.save('qrng_bits.npy', bits)
# Эти функции живут в репозитории photoelectric-quantum-random-number-generator.
# Для эксперимента здесь достаточно BufferedQRNGSource поверх уже собранного файла битов.
# Если файла битов ещё нет — используем use_fake=True для отладки пайплайна.