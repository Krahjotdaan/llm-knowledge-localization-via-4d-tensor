"""Лосс локализации знаний по темам.

Отличие от train.ipynb: нет жёсткого purity-штрафа, который принуждает
«держать тему строго в своём слоте». Вместо этого мягкая локализация:
  - correct-group mass: масса группы правильной темы должна доминировать (мягко)
  - separation: энтропия распределения по группам (разделение)

Это соответствует идее «структура должна возникать, а не навязываться»
(статья + мотивация про пластичные отделы мозга).
"""
import torch
import torch.nn.functional as F
from typing import Optional, Tuple


def topic_groups_to_group_energy(energy: torch.Tensor, groups) -> torch.Tensor:
    """energy: (N, topic_size) -> (N, num_groups) сумма энергии по группам слотов."""
    device = energy.device
    group_energy = torch.zeros(energy.shape[0], len(groups), device=device)
    for g_idx, slots in enumerate(groups):
        idx = torch.tensor(slots, device=device, dtype=torch.long)
        group_energy[:, g_idx] = energy.index_select(1, idx).sum(dim=1)
    return group_energy


def custom_loss_fn(logits, labels, energy, mask, topic_ids,
                   groups, lambda_localization=1.0, lambda_separation=0.5):
    """logits: (B, S, V), labels: (B, S), energy: (N, topic_size),
    mask: (N, topic_size) бинарная маска выстрелов, topic_ids: (B,),
    groups: список списков слотов для каждой темы."""
    ce_loss = F.cross_entropy(
        logits.reshape(-1, logits.size(-1)), labels.reshape(-1), ignore_index=-100
    )

    device = logits.device
    loc_loss = torch.tensor(0.0, device=device)
    sep_loss = torch.tensor(0.0, device=device)

    if energy is not None:
        B, S = labels.shape
        num_groups = len(groups)
        N = energy.shape[0]

        # Маска выстрелов -> вероятность по слотам
        # Используем только активные слоты (выстрелившие)
        active_energy = energy * mask  # (N, topic)
        # Суммируем по группам
        group_energy = topic_groups_to_group_energy(active_energy, groups)  # (N, num_groups)
        # Нормализация в распределение по группам
        eps = 1e-8
        group_probs = F.softmax(group_energy / (group_energy.sum(dim=1, keepdim=True) + eps), dim=1)

        # Раскрываем topic_ids до (N,)
        expanded_topic_ids = topic_ids.unsqueeze(1).expand(B, S).reshape(-1)
        n = min(N, expanded_topic_ids.shape[0])
        gprobs = group_probs[:n]
        tids = expanded_topic_ids[:n]

        # Мягкая локализация: масса правильной группы должна быть высокой
        correct_mass = gprobs.gather(1, tids.unsqueeze(1)).squeeze(1)
        loc_loss = (1.0 - correct_mass).mean()

        # Разделение: энтропия распределения по группам (минимизируем -> слоты специализируются)
        entropy = -torch.sum(gprobs * torch.log(gprobs + 1e-9), dim=1)
        max_entropy = torch.log(torch.tensor(float(num_groups), device=device))
        sep_loss = (entropy / max_entropy).mean()

    total = ce_loss + (lambda_localization * loc_loss) + (lambda_separation * sep_loss)
    return total, ce_loss, loc_loss, sep_loss