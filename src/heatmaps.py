"""Хитмапы локализации знаний по группам тем + MC-ensemble (стабильность).

Перенос generate_heatmaps из train.ipynb, но:
  - агрегация по ГРУППАМ слотов (5 тем), а не по 64 слотам
  - MC-ensemble: несколько стохастических прогонов для проверки устойчивости локализации
  - не накапливает GPU-активации
"""
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import torch

from linear4d import Linear4D
from config import TOPICS, EVALS_DIR, build_topic_groups
from model_utils import set_routing_all


def collect_group_activation(model, dataloader_iter, device, num_batches=6, max_per_topic=20,
                             noise_source=None, spike_every=1, hard_mask=True,
                             qrng_layers=("o_proj", "q_proj"), qrng_emulate_blocks=None):
    """Собирает энергию по группам тем для каждого входного топика.

    Возвращает dict: topic_name -> list of (num_groups,) массивы (средняя энергия по группам).
    Перед каждым forward задаёт routing (для КГСЧ-стохастики и жёсткой маски хитмап).
    """
    activations_buffer = {t: [] for t in TOPICS}
    collected = 0

    with torch.no_grad():
        try:
            for _ in range(num_batches):
                batch = next(dataloader_iter)
                input_ids = batch['input_ids'].to(device)
                attention_mask = batch['attention_mask'].to(device)
                topics = batch['topics']

                # Задать routing: жёсткая маска для хитмап, КГСЧ-стохастика для MC-ensemble
                set_routing_all(model, noise_source=noise_source, spike_every=spike_every,
                                current_step=0, hard_mask=hard_mask,
                                qrng_layers=qrng_layers, qrng_emulate_blocks=qrng_emulate_blocks)
                _ = model(input_ids=input_ids, attention_mask=attention_mask)

                # Агрегируем энергию по всем Linear4D слоям
                total_energy = None
                for _, module in model.named_modules():
                    if isinstance(module, Linear4D) and module.get_activation() is not None:
                        energy = module.get_activation().cpu()  # (N, topic_size)
                        B = len(topics)
                        S = energy.shape[0] // B
                        per_sample = energy.view(B, S, -1).mean(dim=1)  # (B, topic_size)
                        if total_energy is None:
                            total_energy = per_sample
                        else:
                            total_energy = total_energy + per_sample

                if total_energy is None:
                    continue

                for i, topic_name in enumerate(topics):
                    if topic_name in activations_buffer and len(activations_buffer[topic_name]) < max_per_topic:
                        activations_buffer[topic_name].append(total_energy[i])
                        collected += 1
                if collected >= len(TOPICS) * max_per_topic:
                    break
        except StopIteration:
            pass

    return activations_buffer


def generate_heatmap(model, dataloader_iter, device, step, cfg, save_path=None):
    """Генерирует хитмапу: строки = входные темы, столбцы = группы слотов."""
    groups = build_topic_groups(cfg.topic_size, cfg.topic_axis_size)
    activations_buffer = collect_group_activation(
        model, dataloader_iter, device,
        noise_source=None, spike_every=cfg.qrng_spike_every, hard_mask=True,
        qrng_layers=cfg.qrng_layers, qrng_emulate_blocks=cfg.qrng_emulate_blocks,
    )

    matrix = []
    labels = []
    for t in TOPICS:
        if activations_buffer[t]:
            stacked = torch.stack(activations_buffer[t], dim=0)  # (k, topic_size)
            mean_energy = stacked.float().mean(dim=0).numpy()
            # Агрегируем по группам
            group_mean = np.array([
                mean_energy[slots].sum() for slots in groups
            ])
            matrix.append(group_mean)
            labels.append(t)

    if not matrix:
        print("No data.")
        return None

    matrix = np.array(matrix)
    row_sums = matrix.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1
    matrix_norm = matrix / row_sums

    plt.figure(figsize=(12, 6))
    sns.heatmap(matrix_norm, annot=True, fmt='.2f', cmap='viridis',
                xticklabels=TOPICS, yticklabels=labels)
    plt.title(f"Topic Group Activation Heatmap (Step {step})")
    plt.xlabel("Topic Group (слот-группа)")
    plt.ylabel("Input Data Category")

    save_path = save_path or os.path.join(EVALS_DIR, f"heatmap_step_{step}.png")
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path)
    plt.close()
    print(f"Heatmap saved: {save_path}")

    # Числовая метрика локализации: средняя диагональ
    diag = np.trace(matrix_norm) / matrix_norm.shape[0]
    print(f"Mean diagonal (локализация): {diag:.4f}")
    return matrix_norm


def mc_ensemble_heatmap(model, eval_loader_iter, device, step, cfg, noise_source,
                         mc_samples=10, save_path=None):
    """MC-ensemble: несколько стохастических прогонов -> средняя хитмапа и стабильность."""
    groups = build_topic_groups(cfg.topic_size, cfg.topic_axis_size)
    runs = []
    for mc in range(mc_samples):
        # Каждый прогон со своей стохастикой (noise_source), собираем и сбрасываем активации
        activations_buffer = collect_group_activation(
            model, eval_loader_iter, device,
            noise_source=noise_source, spike_every=cfg.qrng_spike_every, hard_mask=True,
            qrng_layers=cfg.qrng_layers, qrng_emulate_blocks=cfg.qrng_emulate_blocks,
        )
        matrix = []
        for t in TOPICS:
            if activations_buffer[t]:
                stacked = torch.stack(activations_buffer[t], dim=0)
                mean_energy = stacked.float().mean(dim=0).numpy()
                group_mean = np.array([mean_energy[slots].sum() for slots in groups])
                matrix.append(group_mean)
            else:
                matrix.append(np.zeros(len(groups)))
        runs.append(np.array(matrix))
        if noise_source is not None:
            noise_source.reset()

    runs = np.array(runs)  # (mc, num_topics, num_groups)
    mean_matrix = runs.mean(axis=0)
    std_matrix = runs.std(axis=0)

    # Нормализация
    row_sums = mean_matrix.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1
    mean_norm = mean_matrix / row_sums

    plt.figure(figsize=(14, 6))
    plt.subplot(1, 2, 1)
    sns.heatmap(mean_norm, annot=True, fmt='.2f', cmap='viridis',
                xticklabels=TOPICS, yticklabels=TOPICS)
    plt.title(f"MC-ensemble mean (Step {step})")
    plt.xlabel("Topic Group")
    plt.ylabel("Input Data Category")

    plt.subplot(1, 2, 2)
    sns.heatmap(std_matrix, cmap='magma',
                xticklabels=TOPICS, yticklabels=TOPICS)
    plt.title(f"MC-ensemble std (Step {step}) — устойчивость")
    plt.xlabel("Topic Group")
    plt.ylabel("Input Data Category")

    save_path = save_path or os.path.join(EVALS_DIR, f"mc_heatmap_step_{step}.png")
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path)
    plt.close()

    diag = np.trace(mean_norm) / mean_norm.shape[0]
    # Стабильность: средний диагональный std (ниже = устойчивее)
    diag_std = np.mean([std_matrix[i, i] for i in range(std_matrix.shape[0])])
    print(f"MC heatmap saved: {save_path}")
    print(f"Mean diagonal: {diag:.4f}, diagonal std: {diag_std:.4f}")
    return mean_norm, std_matrix