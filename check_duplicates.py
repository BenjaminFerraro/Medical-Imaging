
import hashlib
from collections import defaultdict
from pathlib import Path

import cv2

from main import discover, prepare_splits

DATA_DIR = Path("data_clean")
SEED = 42

df = discover(DATA_DIR)
train, val, test, official = prepare_splits(df, SEED)

splits = {
    "train": train,
    "val": val,
    "test": test,
}

print("=== Dataset audit ===")
print("Official split:", official)

for name, frame in splits.items():
    print(f"{name}: {len(frame)} images")


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def pixel_hash(path):
    # Decode original image without resizing.
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise RuntimeError(f"Cannot read {path}")

    h = hashlib.sha256()
    h.update(str(image.shape).encode())
    h.update(image.tobytes())
    return h.hexdigest()


def audit(hash_function, description):
    groups = defaultdict(list)

    for split_name, frame in splits.items():
        for path in frame["path"]:
            signature = hash_function(path)
            groups[signature].append((split_name, path))

    cross_split = []

    for items in groups.values():
        split_names = {item[0] for item in items}
        if len(split_names) > 1:
            cross_split.append(items)

    print(f"\n=== {description} ===")
    print("Cross-split duplicate groups:", len(cross_split))
    print(
        "Images involved:",
        sum(len(group) for group in cross_split)
    )

    for group in cross_split[:10]:
        print("\nDuplicate group:")
        for split_name, path in group:
            print(f"  [{split_name}] {path}")

    return cross_split


exact = audit(sha256_file, "Exact file duplicates")
pixels = audit(pixel_hash, "Identical decoded grayscale images")

print("\n=== SUMMARY ===")
print("Exact duplicate groups:", len(exact))
print("Identical pixel groups:", len(pixels))

if not exact and not pixels:
    print("PASS: No exact cross-split duplicates detected.")
else:
    print("WARNING: Cross-split duplicates detected.")

print(
    "Note: This does not detect resized, cropped, "
    "or otherwise altered near-duplicates."
)
