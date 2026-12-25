import csv
import hashlib
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.io import loadmat

DATA_DIR = Path("data")
TRAIN_LIST = DATA_DIR / "train_list.mat"
OUTPUT = Path("manifests/train.csv")
CLASSES_OUTPUT = Path("manifests/classes.txt")
AUDITED = OUTPUT.with_name("train_clean.csv")


def audit(entries: list[str], labels: list[int]) -> list[tuple[str, int]]:
    groups = defaultdict(list)
    for entry, label in sorted(zip(entries, labels, strict=True)):
        path = DATA_DIR / "Images" / entry
        with Image.open(path) as image:
            image.load()
        groups[hashlib.sha256(path.read_bytes()).digest()].append((entry, label))
    clean = []
    for group in groups.values():
        conflict = len({label for _, label in group}) > 1
        if len(group) > 1:
            print("conflicting labels" if conflict else "duplicate", group)
        if not conflict:
            clean.append(group[0])
    return clean

def _text(value) -> str:
    if isinstance(value, np.ndarray):
        value = value.item()
    if isinstance(value, bytes):
        return value.decode()
    return str(value)

def main() -> None:
    mat = loadmat(TRAIN_LIST)
    paths_key = next(
        (key for key in ("file_list", "images", "paths") if key in mat), None
    )
    if paths_key is None or "labels" not in mat:
        raise ValueError(
            f"{TRAIN_LIST} missing file_list/labels keys, got {sorted(mat)}"
        )

    entries = [_text(entry) for entry in np.asarray(mat[paths_key]).flatten()]
    mat_labels = np.asarray(mat["labels"]).flatten().astype(int) - 1
    if len(entries) != len(mat_labels):
        raise ValueError(f"path/label count mismatch: {len(entries)} vs {len(mat_labels)}")

    folders = sorted({entry.split("/")[0] for entry in entries})
    if "classes" in mat:
        class_names = [_text(c) for c in np.asarray(mat["classes"]).flatten()]
    else:
        class_names = folders
    if class_names != folders:
        raise ValueError("mat classes order does not match sorted breed folders")

    folder_to_label = {name: index for index, name in enumerate(class_names)}
    labels = [folder_to_label[entry.split("/")[0]] for entry in entries]
    if labels != mat_labels.tolist():
        raise ValueError("mat labels do not match breed-folder mapping")

    missing = [
        entry for entry in entries if not (DATA_DIR / "Images" / entry).is_file()
    ]
    if missing:
        raise ValueError(f"{len(missing)} images missing, first: {missing[:3]}")

    if len(folders) != 120 or set(Counter(labels).values()) != {100}:
        raise ValueError("Expected 120 breeds with 100 official training examples each")
    clean = audit(entries, labels)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with AUDITED.open("w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["path", "label"])
        writer.writerows((f"Images/{entry}", label) for entry, label in clean)
    print(f"wrote {AUDITED} rows={len(clean)} excluded={len(entries)-len(clean)}")
    with OUTPUT.open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["path", "label"])
        for entry, label in zip(entries, labels):
            writer.writerow([f"Images/{entry}", label])
    CLASSES_OUTPUT.write_text("\n".join(class_names) + "\n")

    counts = [labels.count(i) for i in range(len(class_names))]
    print(f"wrote {OUTPUT} rows={len(entries)} classes={len(class_names)}")
    print(f"per-class min={min(counts)} max={max(counts)}")
    print(f"wrote {CLASSES_OUTPUT}")

if __name__ == "__main__":
    main()
