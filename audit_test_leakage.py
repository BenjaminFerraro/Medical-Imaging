
import hashlib
from collections import defaultdict
from pathlib import Path

import cv2
from main import discover, prepare_splits

df = discover(Path("data"))
train, val, test, official = prepare_splits(df, 42)

def image_hash(path):
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise RuntimeError(f"Could not read {path}")

    h = hashlib.sha256()
    h.update(str(image.shape).encode())
    h.update(image.tobytes())
    return h.hexdigest()

groups = defaultdict(list)

for split_name, frame in [
    ("train", train),
    ("val", val),
    ("test", test)
]:
    for row in frame.itertuples(index=False):
        groups[image_hash(row.path)].append(
            (split_name, row.path, int(row.label))
        )

print("=== CROSS-SPLIT LEAKAGE AUDIT ===")

for target_name in ["train", "val", "test"]:
    other_names = {"train", "val", "test"} - {target_name}

    affected = sum(
        sum(item[0] == target_name for item in group)
        for group in groups.values()
        if any(item[0] in other_names for item in group)
    )

    print(f"{target_name} images duplicated across splits: {affected}")

test_train = sum(
    sum(item[0] == "test" for item in group)
    for group in groups.values()
    if any(item[0] == "train" for item in group)
)

test_val = sum(
    sum(item[0] == "test" for item in group)
    for group in groups.values()
    if any(item[0] == "val" for item in group)
)

conflicts = [
    group for group in groups.values()
    if len({item[2] for item in group}) > 1
]

print("\n=== TEST CONTAMINATION ===")
print("Test images duplicated in training:", test_train)
print("Test images duplicated in validation:", test_val)

print("\n=== LABEL CONSISTENCY ===")
print("Duplicate groups with conflicting labels:", len(conflicts))

for group in conflicts[:5]:
    print("\nConflicting group:")
    for split_name, path, label in group:
        print(split_name, label, path)

print("\nAudit complete.")
