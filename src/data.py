import csv
import random
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from config import Config

@dataclass(frozen=True)
class ImageRecord:
    path: Path
    label: int

# load the dataset
def load_manifest(manifest_path: Path, root: Path, num_classes: int) -> list[ImageRecord]:
    records = []
    with manifest_path.open(newline="") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames is None or not {"path", "label"} <= set(reader.fieldnames):
            raise ValueError(f'manifest {manifest_path} must have path,label columns')
        for line_number, row in enumerate(reader, start=2):
            try:
                label = int(row["label"])
            except (TypeError, ValueError):
                raise ValueError(f"{manifest_path}:{line_number}: label must be an integer") from None
            
            if not 0 <= label < num_classes:
                raise ValueError(f'{manifest_path}:{line_number}: label {label} out of range')
            path = Path(row["path"])
            records.append(ImageRecord(
                path=path if path.is_absolute() else root / path, label=label
            ))
            
    if not records:
        raise ValueError(f'manifest: {manifest_path} is empty')
    return records

def splits(records: list[ImageRecord], *, seed: int, val_ratio: float = 0.1) -> tuple[list[ImageRecord], list[ImageRecord]]:
    if not 0.0 < val_ratio < 1.0:
        raise ValueError("val_ratio must be in 0, 1")
    
    grouped = defaultdict(list) # () not []
    for record in sorted(records, key=lambda r: (r.label, str(r.path))):
        grouped[record.label].append(record)
        
    rng = random.Random(seed)
    train_records = []
    val_records = []
    for label in sorted(grouped):
        class_records = grouped[label][:]
        rng.shuffle(class_records)
        if len(class_records) < 2:
            raise ValueError(f'class {label} needs at least 2 imgs to split')
        val_count = max(1, round(len(class_records) * val_ratio))
        if val_count >= len(class_records):
            raise ValueError(f'class {label}: validation split left no training img')
        val_records.extend(class_records[:val_count])
        train_records.extend(class_records[val_count:])
    
    key = lambda r: (r.label, str(r.path))
    return sorted(train_records, key=key), sorted(val_records, key=key)

class DogDataset(Dataset): # if i name it standalone "Dataset" then it just duplicated the class Dataset
    def __init__(self, records, transform) -> None:
        self.records = records
        self.transform = transform

    def __len__(self) -> int:
        return len(self.records)
    
    def __getitem__(self, index) -> tuple[Any, int]:
        record = self.records[index]
        try:
            with Image.open(record.path) as image:
                pil_image = image.convert("RGB")
        except (OSError, ValueError) as e:
            raise RuntimeError(f'failed to load image {record.path}') from e
        
        return self.transform(pil_image), record.label

def _worker_seed(worker_id: int) -> None:
    random.seed(torch.initial_seed() % 2**32)

def build_dataloaders(train_records, val_records, *, train_transform, val_transform, batch_size, num_workers, pin_memory, seed):
    generator = torch.Generator()
    generator.manual_seed(seed)
    train_loader = DataLoader(
        DogDataset(train_records, train_transform),
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        worker_init_fn=_worker_seed,
        generator=generator,
        persistent_workers=num_workers > 0
    )
    val_loader = DataLoader(
        DogDataset(val_records, val_transform),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        worker_init_fn=_worker_seed,
        persistent_workers=num_workers > 0
    )
    
    return train_loader, val_loader

def loaders(config, manifest_path, *, train_transform, val_transform, batch_size):
    records = load_manifest(manifest_path, config.paths.data, config.model.num_classes)
    train_records, val_records = splits(records, seed=config.training.seed)
    
    return build_dataloaders(
        train_records,
        val_records,
        train_transform=train_transform,
        val_transform=val_transform,
        batch_size=batch_size,
        num_workers=config.data.num_workers,
        pin_memory=config.data.pin_memory,
        seed=config.training.seed
    )
