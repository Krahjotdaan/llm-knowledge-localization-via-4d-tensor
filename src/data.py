"""Датасет, коллейт и загрузка данных для эксперимента локализации.

Перенос из train.ipynb с исправлениями:
  - добавлено отдельное eval-разделение (не на train-данных)
  - фиксированный маппинг тем (TOPIC_TO_ID)
"""
import os
import time
from pathlib import Path
from typing import Iterable, Dict, List

import torch
from torch.utils.data import DataLoader, IterableDataset

from datasets import load_dataset, Features, Value, Dataset, load_from_disk, concatenate_datasets
from transformers import PreTrainedTokenizer
from huggingface_hub.utils import HfHubHTTPError
from requests.exceptions import ReadTimeout, ConnectionError as RequestsConnectionError

from config import (
    PROJECT_ROOT,
    DATASET_CACHE_DIR,
    PILE_REPO,
    SUBSET_MAP,
    TOPIC_TO_ID,
)

COMMON_FEATURES = Features({
    "text": Value("string"),
    "topic_label": Value("string"),
    "is_pure": Value("bool"),
})


def _find_text_key(example):
    for candidate in ("text", "content", "body"):
        if candidate in example:
            return candidate
    for k, v in example.items():
        if isinstance(v, str):
            return k
    raise KeyError(f"No text-like field found in example keys: {list(example.keys())}")


def _standardize(example, topic_name, is_pure):
    key = _find_text_key(example)
    return {"text": example[key], "topic_label": topic_name, "is_pure": is_pure}


def _load_subset_with_retry(subset_name, samples_per_topic, access_token,
                             max_retries=4, base_delay=5):
    last_error = None
    for attempt in range(1, max_retries + 1):
        try:
            ds = load_dataset(
                PILE_REPO, subset_name, split="train",
                streaming=True, token=access_token,
            )
            ds = ds.take(samples_per_topic)
            first = next(iter(ds))
            return ds, first
        except (ReadTimeout, RequestsConnectionError, HfHubHTTPError) as e:
            last_error = e
            wait = base_delay * (2 ** (attempt - 1))
            print(f"  Attempt {attempt}/{max_retries} failed ({type(e).__name__}: {e}). "
                  f"Retrying in {wait}s...")
            time.sleep(wait)
    raise RuntimeError(f"Failed to load subset '{subset_name}' after {max_retries} attempts") from last_error


def prepare_dataset_cached(samples_per_topic: int = 20000, seed: int = 42,
                            access_token: str = None, project_root=None,
                            eval_frac: float = 0.05):
    """Возвращает (train_ds, eval_ds) с кэшированием на диск."""
    root = Path(project_root) if project_root else PROJECT_ROOT
    cache_path = DATASET_CACHE_DIR / f"pile_{samples_per_topic}_per_topic"
    eval_cache_path = DATASET_CACHE_DIR / f"pile_{samples_per_topic}_per_topic_eval"

    # 1. Оба кэша есть -> загружаем оба
    if cache_path.exists() and eval_cache_path.exists():
        print(f"[dataset] Loading cached train+eval from disk...")
        train_ds = load_from_disk(str(cache_path))
        eval_ds = load_from_disk(str(eval_cache_path))
        print(f"[dataset] Loaded {len(train_ds)} train, {len(eval_ds)} eval examples.")
        return train_ds, eval_ds

    # 2. Нет eval-кэша. Загружаем или строим train, выделяем eval, сохраняем ТОЛЬКО eval.
    #    (train-кэш не перезаписываем — это вызывает PermissionError в datasets.save_to_disk)
    built_train = False
    if cache_path.exists():
        train_ds = load_from_disk(str(cache_path))
    else:
        train_ds = _build_dataset(samples_per_topic, access_token, seed)
        built_train = True

    # Отделяем eval-часть
    n_eval = max(1, int(len(train_ds) * eval_frac))
    n_train = len(train_ds) - n_eval
    train_ds, eval_ds = train_ds.select(range(n_train)), train_ds.select(range(n_train, len(train_ds)))

    # Сохраняем eval-кэш всегда; train-кэш только при первом построении
    eval_ds.save_to_disk(str(eval_cache_path))
    if built_train:
        # На новый train-путь пишем тоже (если строился с нуля)
        train_ds.save_to_disk(str(cache_path))
    print(f"[dataset] Ready {len(train_ds)} train, {len(eval_ds)} eval "
          f"(train cached={cache_path.exists()}, eval cached={eval_cache_path.exists()}).")
    return train_ds, eval_ds


def _build_dataset(samples_per_topic, access_token, seed):
    print(f"[dataset] No cache found, building (one-time download)...")
    datasets_list = []
    for i, topic_name in enumerate(SUBSET_MAP, 1):
        subset_name, is_pure = SUBSET_MAP[topic_name]
        print(f"{i}/{len(SUBSET_MAP)} Loading {topic_name} ({subset_name})...")
        try:
            ds, first_example = _load_subset_with_retry(subset_name, samples_per_topic, access_token)
            orig_columns = list(first_example.keys())
            ds = ds.map(lambda ex, tn=topic_name, ip=is_pure: _standardize(ex, tn, ip),
                        remove_columns=orig_columns)
            ds = ds.cast(COMMON_FEATURES)
            examples = list(ds)
            materialized = Dataset.from_list(examples)
            datasets_list.append(materialized)
            print(f"{topic_name} loaded ({len(materialized)} rows).")
        except Exception as e:
            print(f"Error loading {topic_name} after retries: {e}")

    if not datasets_list:
        raise ValueError("No datasets were successfully loaded!")
    final_ds = concatenate_datasets(datasets_list)
    final_ds = final_ds.shuffle(seed=seed)
    return final_ds


def collate_fn(batch: List[Dict], tokenizer: PreTrainedTokenizer, seq_len: int) -> Dict[str, torch.Tensor]:
    texts = [item['text'] for item in batch]
    topic_labels = [item['topic_label'] for item in batch]
    topic_ids = [TOPIC_TO_ID[label] for label in topic_labels]
    purity_flags = [item['is_pure'] for item in batch]

    encodings = tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=seq_len,
        return_tensors="pt",
    )

    return {
        "input_ids": encodings.input_ids,
        "attention_mask": encodings.attention_mask,
        "labels": encodings.input_ids.clone(),
        "topics": topic_labels,
        "topic_ids": torch.tensor(topic_ids, dtype=torch.long),
        "purity_flags": torch.tensor(purity_flags, dtype=torch.bool),
    }


class StreamDataset(IterableDataset):
    def __init__(self, ds):
        self.ds = ds

    def __iter__(self) -> Iterable:
        return iter(self.ds)


def make_dataloaders(train_ds, eval_ds, tokenizer, cfg):
    train_stream = StreamDataset(train_ds)
    eval_stream = StreamDataset(eval_ds)

    train_loader = DataLoader(
        train_stream,
        batch_size=cfg.batch_size,
        collate_fn=lambda b: collate_fn(b, tokenizer, cfg.seq_len),
    )
    eval_loader = DataLoader(
        eval_stream,
        batch_size=cfg.eval_batch_size,
        collate_fn=lambda b: collate_fn(b, tokenizer, cfg.seq_len),
    )
    return train_loader, eval_loader