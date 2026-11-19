
import csv
import hashlib
import shutil
from pathlib import Path

import cv2

from main import CLASSES, discover, prepare_splits

SOURCE = Path("data")
DEST = Path("data_clean")
SEED = 42

# Never overwrite an existing cleaned dataset.
if DEST.exists():
    raise RuntimeError(
        "data_clean already exists. Inspect or rename it "
        "before running this script again."
    )

df = discover(SOURCE)
train, val, test, official = prepare_splits(df, SEED)

# Retain original test examples first, then validation,
# then training. Remove other identical-image copies.
partitions = [
    ("test", test),
    ("val", val),
    ("train", train),
]

def image_hash(path):
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise RuntimeError(f"Unreadable image: {path}")

    digest = hashlib.sha256()
    digest.update(str(image.shape).encode())
    digest.update(image.tobytes())
    return digest.hexdigest()

seen = {}
records = []

for split_name, frame in partitions:
    retained = 0
    removed = 0

    for index, row in enumerate(frame.itertuples(index=False)):
        source_path = Path(row.path)
        signature = image_hash(source_path)

        if signature in seen:
            removed += 1
            records.append({
                "split": split_name,
                "source": str(source_path),
                "status": "removed_duplicate",
                "duplicate_of": seen[signature],
                "destination": "",
                "sha256_pixels": signature,
            })
            continue

        class_name = CLASSES[int(row.label)]
        destination_dir = DEST / split_name / class_name
        destination_dir.mkdir(parents=True, exist_ok=True)

        filename = f"{index:05d}_{source_path.name}"
        destination = destination_dir / filename

        shutil.copy2(source_path, destination)

        seen[signature] = str(destination)
        retained += 1

        records.append({
            "split": split_name,
            "source": str(source_path),
            "status": "retained",
            "duplicate_of": "",
            "destination": str(destination),
            "sha256_pixels": signature,
        })

    print(
        f"{split_name}: retained={retained}, "
        f"removed={removed}",
        flush=True
    )

with open(
    DEST / "cleaning_manifest.csv",
    "w",
    newline="",
    encoding="utf-8"
) as file:
    writer = csv.DictWriter(file, fieldnames=[
        "split",
        "source",
        "status",
        "duplicate_of",
        "destination",
        "sha256_pixels",
    ])
    writer.writeheader()
    writer.writerows(records)

print("\nClean dataset saved to:", DEST.resolve())
print("Original images remain untouched.")
print("Cleaning manifest saved.")
