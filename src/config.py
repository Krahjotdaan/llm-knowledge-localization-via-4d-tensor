"""Конфигурация эксперимента локализации знаний через 4D-тензор с КГСЧ-routing.

Уровни:
  B - детерминированная разреженная бинарная тема-активация (порог + surrogate-gradient)
  C - стохастический КГСЧ-routing (спайк по биту квантового генератора случайных чисел)

Соотношение тем:
  topic_size = 64  (делитель размерностей для TT-разложения)
  5 семантических тем (github, science, general, math, mixed) -> группы слотов.
  Границы групп могут быть пластичными (обучаемыми) на уровне модели.
"""
from dataclasses import dataclass, field
from typing import Dict, Tuple, List, Optional
from pathlib import Path


# Проект-корень (родительский каталог относительно src/)
PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = PROJECT_ROOT
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"
EVALS_DIR = PROJECT_ROOT / "evals"
HF_CACHE_DIR = PROJECT_ROOT / ".hf_cache"
DATASET_CACHE_DIR = PROJECT_ROOT / ".dataset_cache"

# Маппинг семантических тем -> id (порядок важен, используется в датасете и хитмапах)
TOPICS = ["github", "pubmed_abstracts", "wikipedia", "arxiv", "stackexchange"]
TOPIC_TO_ID: Dict[str, int] = {t: i for i, t in enumerate(TOPICS)}
ID_TO_TOPIC: Dict[int, str] = {i: t for t, i in TOPIC_TO_ID.items()}

# Категории датасета The Pile -> (репозиторий-подмножество, is_pure)
PILE_REPO = "ArmelR/the-pile-splitted"
SUBSET_MAP: Dict[str, Tuple[str, bool]] = {
    "github": ("Github", True),
    "pubmed_abstracts": ("PubMed Abstracts", True),
    "wikipedia": ("Wikipedia (en)", True),
    "arxiv": ("ArXiv", True),
    "stackexchange": ("StackExchange", False),
}


@dataclass
class ExperimentConfig:
    # --- Модель ---
    model_id: str = "Qwen/Qwen3.5-4B"
    hidden_size: int = 2560
    topic_axis_size: int = 5          # число семантических тем
    block_size: int = 512             # hidden // topic_axis_size (для проверки конфига)

    # --- TT-разложение ---
    topic_size: int = 64              # число осей тензора (делитель размерностей)
    bond_dim: int = 64

    # --- Данные ---
    samples_per_topic: int = 20000
    batch_size: int = 8               # уменьшено против 16 для GPU 16GB
    seq_len: int = 256                # уменьшено против 512 для GPU 16GB
    eval_batch_size: int = 4

    # --- Оптимизация ---
    learning_rate: float = 5e-5
    epochs: int = 3
    max_steps: int = 200              # малое число шагов для этапа проверки
    grad_accum_steps: int = 2         # накопление градиента для эффективного батча

    # --- Уровень B (разреженная бинарная активация) ---
    b_threshold: float = 0.5          # порог выстрела (в нормированных единицах)
    b_temperature_start: float = 1.0  # температура в начале
    b_temperature_end: float = 0.1    # температура в конце (annealing)
    energy_scale: float = 64.0        # нормализация энергии перед sigmoid (sqrt(bond_dim))

    # --- Уровень C (КГСЧ-стохастика) ---
    use_qrng: bool = True             # включать ли стохастический routing
    qrng_bits_file: str = "qrng_bits.npy"   # файл с битами КГСЧ (в корне проекта)
    qrng_raw_bits_file: str = "qrng_raw_bits.npy"
    qrng_spike_every: int = 8         # эмулировать стохастику не на каждом токене
    # Только o_proj (8 слоёв): расход ~26M бит при batch=8, seq=256, topic=64, max_steps=200
    # (в 2 раза меньше, чем o_proj+q_proj ~52M, чтобы 50M бит хватало с запасом)
    qrng_layers: List[str] = field(default_factory=lambda: ["o_proj"])
    # None = эмулировать на всех блоках (фильтр по имени слоя в qrng_layers).
    # Важно: индексы в списке Linear4D идут как q,k,v,o на блок, поэтому
    # фиксированные индексы могут не совпасть с o_proj/q_proj и отключить стохастику.
    qrng_emulate_blocks: Optional[List[int]] = None

    # --- Лосс ---
    lambda_localization: float = 1.0  # мягкая привязка темы к группе слотов (не жёсткий purity)
    lambda_separation: float = 0.5    # разделение групп (мягкое)

    # --- Проверка/хитмапы ---
    checkpoint_every: int = 200
    eval_every: int = 50
    mc_samples: int = 10              # MC-ensemble прогонов для устойчивости

    def validate(self) -> None:
        # Проверка конфигурации hidden = topic_axis_size * block_size
        assert self.hidden_size == self.topic_axis_size * self.block_size, (
            f"hidden_size ({self.hidden_size}) != topic_axis_size ({self.topic_axis_size}) "
            f"* block_size ({self.block_size})"
        )
        assert self.topic_axis_size == len(TOPICS), (
            f"topic_axis_size ({self.topic_axis_size}) != len(TOPICS) ({len(TOPICS)})"
        )
        # topic_size должен делить hidden_size для TT-разложения
        assert self.hidden_size % self.topic_size == 0, (
            f"hidden_size ({self.hidden_size}) не делится на topic_size ({self.topic_size})"
        )


def build_topic_groups(topic_size: int = 64, num_topics: int = 5) -> List[List[int]]:
    """Распределяет слоты тензора по группам семантических тем.

    Возвращает список: для каждой темы -> список индексов слотов.
    Границы групп фиксированы (start = i*step), но на уровне модели их можно
    делать пластичными через обучаемые веса.
    """
    step = topic_size // num_topics
    groups: List[List[int]] = []
    for i in range(num_topics):
        start = i * step
        # последняя группа забирает остаток, если topic_size не делится нацело
        end = (i + 1) * step if i < num_topics - 1 else topic_size
        groups.append(list(range(start, end)))
    return groups