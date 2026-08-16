"""Утилиты модификации модели: замена линейных слоёв на Linear4D, заморозка.

Перенос modify_model из train.ipynb с исправлением: создаётся ОДИН оптимизатор
только для trainable-параметров (в оригинале был двойной AdamW — баг).
"""
import torch
import torch.nn as nn
from math import gcd
from typing import Optional, Tuple, List

from linear4d import Linear4D


def find_max_common_topic_size(model, layer_name_filters, max_topic_size=64):
    """Находит наибольший topic_size, на который делятся все in/out matched слоёв."""
    dims = []
    for name, module in model.named_modules():
        if isinstance(module, torch.nn.Linear) and any(f in name for f in layer_name_filters):
            dims.append(module.in_features)
            dims.append(module.out_features)

    if not dims:
        raise ValueError(f"No Linear layers matched filters {layer_name_filters}")

    common = reduce_gcd(dims)
    topic_size = common
    while topic_size > max_topic_size:
        topic_size //= 2
    return topic_size, common


def reduce_gcd(dims):
    from functools import reduce
    return reduce(gcd, dims)


def modify_model(model, layer_name_filters=("q_proj", "k_proj", "v_proj", "o_proj"),
                 topic_size=None, bond_dim=64, max_topic_size=64,
                 b_threshold=0.5, temperature=1.0, energy_scale=64.0):
    """Заменяет Linear-слои (по фильтрам) на Linear4D. Возвращает (model, topic_size)."""
    already_modified = any(isinstance(m, Linear4D) for m in model.modules())
    if already_modified:
        raise RuntimeError(
            "Model already contains Linear4D layers — modify_model() was likely "
            "called twice. Reload the model from scratch first."
        )

    if topic_size is None:
        topic_size, common_gcd = find_max_common_topic_size(model, layer_name_filters, max_topic_size)
        print(f"Auto-selected topic_size={topic_size} (gcd of all matched dims = {common_gcd})")

    count = 0
    skipped = []
    for name, module in list(model.named_modules()):
        if isinstance(module, torch.nn.Linear) and any(f in name for f in layer_name_filters):
            if module.in_features % topic_size == 0 and module.out_features % topic_size == 0:
                block_in = module.in_features // topic_size
                block_out = module.out_features // topic_size
                parent_name = ".".join(name.split('.')[:-1])
                parent_module = dict(model.named_modules())[parent_name]
                layer_name = name.split('.')[-1]
                new_layer = Linear4D(
                    module, topic_size, block_in, block_out,
                    bond_dim=bond_dim,
                    b_threshold=b_threshold,
                    temperature=temperature,
                    energy_scale=energy_scale,
                )
                setattr(parent_module, layer_name, new_layer)
                count += 1
            else:
                skipped.append((name, module.in_features, module.out_features))

    print(f"Modified {count} layers with topic_size={topic_size}.")
    if skipped:
        print(f"Skipped {len(skipped)} layers (dims not divisible by topic_size): {skipped[:3]}...")
    return model, topic_size


def freeze_and_get_trainable(model) -> List[torch.nn.Parameter]:
    """Замораживает всю модель, обучаемыми оставляет только ядра Linear4D.

    Возвращает список trainable-параметров. Исправлен баг двойного оптимизатора."""
    for name, param in model.named_parameters():
        param.requires_grad = False

    for module in model.modules():
        if isinstance(module, Linear4D):
            for p in module.cores:
                p.requires_grad = True

    trainable = [p for p in model.parameters() if p.requires_grad]
    n_params = sum(p.numel() for p in trainable)
    print(f"Trainable params: {len(trainable)} tensors, {n_params:,} elements")
    return trainable


def get_linear4d_modules(model):
    """Список (имя, модуль) всех Linear4D слоёв в модели."""
    return [(name, m) for name, m in model.named_modules() if isinstance(m, Linear4D)]


def set_temperature_all(model, temperature: float):
    for _, m in get_linear4d_modules(model):
        m.set_temperature(temperature)


def set_routing_all(model, noise_source=None, spike_every=1, current_step=0,
                    qrng_layers=("o_proj", "q_proj"),
                    qrng_emulate_blocks=None, hard_mask=False):
    """Задаёт routing-параметры для Linear4D слоёв.

    Экономия битов КГСЧ:
      - qrng_layers: только эти проекции получают стохастику (уровень C)
      - qrng_emulate_blocks: только эти блоки (по индексу в списке Linear4D) получают стохастику
      - остальные Linear4D -> уровень B (noise_source=None)
      - hard_mask: жёсткий zero для хитмап/инференса
    """
    modules4d = get_linear4d_modules(model)
    for i, (name, m) in enumerate(modules4d):
        block_ok = (qrng_emulate_blocks is None) or (i in qrng_emulate_blocks)
        layer_ok = any(f in name for f in qrng_layers)
        if block_ok and layer_ok:
            m.set_routing(noise_source=noise_source, spike_every=spike_every,
                          current_step=current_step, hard_mask=hard_mask)
        else:
            m.set_routing(noise_source=None, spike_every=1, current_step=0,
                          hard_mask=hard_mask)


def get_temperature(model) -> float:
    modules = get_linear4d_modules(model)
    return modules[0][1].temperature if modules else 1.0