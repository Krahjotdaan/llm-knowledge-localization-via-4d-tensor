"""Linear4D: TT-подобная аппроксимация nn.Linear с тема-осью и стохастическим routing.

Уровни B и C в одном слое (флаг noise_source):
  B - детерминированная разреженная бинарная тема-активация (порог + surrogate-gradient)
  C - стохастический КГСЧ-routing (спайк по биту квантового генератора)

Применение маски выхода (зафиксировано в плане):
  обучение: мягкий surrogate (неактивные слоты получают градиент через prob)
  хитмапы/инференс: жёсткий zero (чистая разреженность)

Исправлен баг памяти из train.ipynb: активации не копятся на GPU постоянно,
а собираются и по необходимости копируются на CPU.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


class Linear4D(nn.Module):
    def __init__(self, original_linear, topic_size, block_size_in, block_size_out,
                 bond_dim=64, b_threshold=0.5, temperature=1.0, energy_scale=64.0):
        super().__init__()
        self.in_features = original_linear.in_features
        self.out_features = original_linear.out_features
        self.topic_size = topic_size
        self.block_size_in = block_size_in
        self.block_size_out = block_size_out
        self.bond_dim = bond_dim

        assert self.in_features == topic_size * block_size_in, \
            f"{self.in_features} != {topic_size}*{block_size_in}"
        assert self.out_features == topic_size * block_size_out, \
            f"{self.out_features} != {topic_size}*{block_size_out}"

        weight_data = original_linear.weight.data.detach().clone()  # [out, in]
        bias_data = original_linear.bias.data.detach().clone() if original_linear.bias is not None else None

        init_std = weight_data.std().item()
        dtype = torch.bfloat16  # force bf16, иначе float32/bf16 конфликт
        # Важно: создавать ядра на том же устройстве, что и веса оригинального слоя.
        # modify_model вызывается ПОСЛЕ model.to(device), поэтому original_linear.weight
        # уже на CUDA -> новые ядра будут на CUDA (иначе RuntimeError в einsum).
        device = original_linear.weight.device

        self.cores = nn.ParameterList([
            nn.Parameter((torch.randn(block_size_in, bond_dim, device=device) * init_std).to(dtype)),
            nn.Parameter((torch.randn(bond_dim, topic_size, bond_dim, device=device) * init_std).to(dtype)),
            nn.Parameter((torch.randn(bond_dim, topic_size, bond_dim, device=device) * init_std).to(dtype)),
            nn.Parameter((torch.randn(bond_dim, block_size_out, device=device) * init_std).to(dtype)),
        ])

        if bias_data is not None:
            self.bias = nn.Parameter(bias_data.to(device).to(dtype))
        else:
            self.register_parameter('bias', None)

        # Параметры уровня B/C
        self.b_threshold = b_threshold
        self.temperature = temperature
        self.energy_scale = energy_scale

        # Буфер активаций: не тензор на GPU постоянно, а список/опциональный тензор,
        # который собирается в цикле и сбрасывается после использования.
        self._energy = None          # (N, topic_size) энергия последнего forward
        self._mask = None            # (N, topic_size) бинарная маска последнего forward
        self._mode = 'b'             # 'b' или 'c' (для логирования)
        # Параметры routing (уровень C) — задаются глобально через set_routing
        self._routing_noise_source = None
        self._routing_spike_every = 1
        self._routing_step = 0
        self._routing_hard_mask = False

    # --- Параметры уровня C ---
    def set_temperature(self, temperature: float):
        self.temperature = temperature

    def reset_activations(self):
        self._energy = None
        self._mask = None

    # --- Параметры routing (уровень C) ---
    # model.forward не передаёт noise_source в каждый Linear4D автоматически,
    # поэтому пайплайн задаёт их глобально через set_routing перед прогоном.
    def set_routing(self, noise_source=None, spike_every=1, current_step=0, hard_mask=False):
        self._routing_noise_source = noise_source
        self._routing_spike_every = max(1, int(spike_every))
        self._routing_step = int(current_step)
        self._routing_hard_mask = bool(hard_mask)

    def get_activation(self) -> Optional[torch.Tensor]:
        return self._energy

    def get_mask(self) -> Optional[torch.Tensor]:
        return self._mask

    def forward(self, x: torch.Tensor, noise_source=None, current_step=None,
                spike_every=None, hard_mask=False) -> torch.Tensor:
        """x: (B, S, H). noise_source: источник битов КГСЧ (или None -> уровень B).
        current_step: глобальный шаг (для экономии битов, эмуляция на кратных spike_every).
        hard_mask: если True -> жёсткий zero (для хитмап/инференса).
        Если noise_source/current_step/spike_every не переданы, используются
        значения, заданные через set_routing() (иначе уровень B)."""
        # Дефолты из set_routing, если не переданы явно
        if noise_source is None:
            noise_source = self._routing_noise_source
        if current_step is None:
            current_step = self._routing_step
        if spike_every is None:
            spike_every = self._routing_spike_every
        # hard_mask из set_routing (для хитмап), если не передан явно
        hard_mask = hard_mask or self._routing_hard_mask
        # Приводим вход к dtype ядер (модель bf16, но вход может прийти float32)
        x = x.to(torch.bfloat16)
        B, S, H = x.shape
        assert H == self.topic_size * self.block_size_in, (
            f"input hidden {H} != topic_size*block_size_in "
            f"({self.topic_size}*{self.block_size_in})"
        )

        x_split = x.view(B, S, self.topic_size, self.block_size_in)
        x_flat = x_split.reshape(-1, self.topic_size, self.block_size_in)
        N = x_flat.shape[0]

        # Core 0: проект блока каждого слота в bond-пространство
        h0 = torch.einsum('ntb,bd->ntd', x_flat, self.cores[0])

        # Core 1: тема-вход гейтирует bond-вектор
        h1 = torch.einsum('ntd,dte->nte', h0, self.cores[1])
        h1_summed = h1.sum(dim=1)  # (N, bond)

        # Core 2: расширение в тема-выходное bond-пространство
        h2 = torch.einsum('ne,etf->ntf', h1_summed, self.cores[2])  # (N, topic, bond)

        # Энергия по тема-слотам (нормализованная)
        energy = torch.sum(h2 ** 2, dim=2) / (self.energy_scale * self.bond_dim)  # (N, topic)

        # --- Уровень B/C: бинарная маска выстрелов слотов ---
        prob = torch.sigmoid((energy - self.b_threshold) / self.temperature)

        emulate = noise_source is not None and (current_step % spike_every == 0)
        if emulate:
            # Уровень C: КГСЧ-стохастика (как StochasticLIF из SNN)
            u = noise_source.sample(prob.shape, device=prob.device) + 0.5  # [0,1]
            spike = (u < prob).float()
            self._mode = 'c'
        else:
            # Уровень B: детерминированный порог
            spike = (prob >= 0.5).float()
            self._mode = 'b'

        # Surrogate-gradient: спайк бинарный, но градиент течёт через prob (ваш трюк из SNN)
        eff = spike - prob.detach() + prob

        # Для хитмап: жёсткая маска; для обучения: мягкая (surrogate)
        mask_for_output = spike if hard_mask else eff
        self._energy = energy.detach()
        self._mask = spike.detach()

        # Core 3: проект bond обратно в выходной блок
        h3 = torch.einsum('ntf,fb->ntb', h2, self.cores[3])  # (N, topic, block_out)

        # Применение маски к выходу (неактивные слоты зануляются)
        h3_masked = h3 * mask_for_output.unsqueeze(-1)

        out_flat = h3_masked.reshape(N, self.topic_size * self.block_size_out)
        out = out_flat.view(B, S, self.out_features)

        if self.bias is not None:
            out = out + self.bias

        # Жёсткий bf16 на выходе, чтобы следующий слой (обычный Linear) не получил float32
        return out.to(torch.bfloat16)