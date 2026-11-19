
import csv
from pathlib import Path

import cv2
import numpy as np

from main import discover, prepare_splits, CLASSES

df = discover(Path("data_clean"))
train, val, test, _ = prepare_splits(df, 42)

LOOKUP = np.unpackbits(
    np.arange(256, dtype=np.uint8)[:, None],
    axis=1
).sum(axis=1)


def phash(path):
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise RuntimeError(f"Unreadable: {path}")

    image = cv2.resize(image, (32, 32))
    image = np.float32(image)

    frequencies = cv2.dct(image)
    low = frequencies[:8, :8].copy()

    # Exclude the DC component from the median.
    median = np.median(low.flatten()[1:])
    bits = (low > median).flatten().astype(np.uint8)

    return int.from_bytes(np.packbits(bits).tobytes(), "big")


def prepare(frame):
    paths = frame.path.tolist()
    hashes = np.array([phash(p) for p in paths], dtype=np.uint64)
    labels = frame.label.to_numpy()
    return paths, hashes, labels


print("Computing perceptual hashes...", flush=True)

data = {
    "train": prepare(train),
    "val": prepare(val),
    "test": prepare(test)
}

results = []

# Compare each cross-split pair once.
comparisons = [
    ("train", "val"),
    ("train", "test"),
    ("val", "test"),
]

for left_name, right_name in comparisons:
    left_paths, left_hashes, left_labels = data[left_name]
    right_paths, right_hashes, right_labels = data[right_name]

    close_count = 0

    for i, query_hash in enumerate(right_hashes):
        differences = np.bitwise_xor(left_hashes, query_hash)

        # Count differing bits across the 64-bit hashes.
        bytes_view = differences.view(np.uint8).reshape(-1, 8)
        distances = LOOKUP[bytes_view].sum(axis=1)

        # Save up to 3 nearest candidates per image.
        nearest = np.argsort(distances)[:3]

        if distances[nearest[0]] <= 8:
            close_count += 1

        for j in nearest:
            distance = int(distances[j])

            if distance <= 8:
                results.append({
                    "split_a": left_name,
                    "split_b": right_name,
                    "path_a": left_paths[j],
                    "path_b": right_paths[i],
                    "class_a": CLASSES[int(left_labels[j])],
                    "class_b": CLASSES[int(right_labels[i])],
                    "hamming_distance": distance
                })

    print(
        f"{left_name} vs {right_name}: "
        f"{close_count} images with a candidate at distance <= 8",
        flush=True
    )

results.sort(key=lambda r: r["hamming_distance"])

output = Path("near_duplicate_candidates.csv")

with output.open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=[
            "split_a", "split_b",
            "path_a", "path_b",
            "class_a", "class_b",
            "hamming_distance"
        ]
    )
    writer.writeheader()
    writer.writerows(results)

print("\n=== NEAR-DUPLICATE AUDIT ===")
print("Candidate pairs:", len(results))
print("Distance 0:", sum(r["hamming_distance"] == 0 for r in results))
print("Distance 1–4:", sum(1 <= r["hamming_distance"] <= 4 for r in results))
print("Distance 5–8:", sum(5 <= r["hamming_distance"] <= 8 for r in results))
print("CSV saved:", output.resolve())
print("Done. No images were modified.")
