
from pathlib import Path
import pandas as pd
import cv2
import matplotlib.pyplot as plt

df = pd.read_csv("near_duplicate_candidates.csv")

# Review a selection from each similarity level.
selected = []

for distance, count in [(0, 3), (2, 8), (4, 8), (6, 4), (8, 4)]:
    subset = df[df.hamming_distance == distance]
    selected.append(subset.head(count))

# Include different-label pairs for comparison.
mismatches = df[
    (df.class_a != df.class_b)
    & (df.hamming_distance <= 4)
]
selected.append(mismatches.head(4))

review = pd.concat(selected).drop_duplicates(
    subset=["path_a", "path_b"]
).reset_index(drop=True)

output_dir = Path("duplicate_review")
output_dir.mkdir(exist_ok=True)

pairs_per_page = 10

for start in range(0, len(review), pairs_per_page):
    page = review.iloc[start:start + pairs_per_page]
    fig, axes = plt.subplots(
        len(page), 2,
        figsize=(12, 3.2 * len(page)),
        squeeze=False
    )

    for row_num, (_, item) in enumerate(page.iterrows()):
        for col_num, side in enumerate(["a", "b"]):
            path = Path(item[f"path_{side}"])
            image = cv2.imread(
                str(path), cv2.IMREAD_GRAYSCALE
            )

            ax = axes[row_num, col_num]

            if image is not None:
                ax.imshow(image, cmap="gray", vmin=0, vmax=255)
            else:
                ax.text(0.5, 0.5, "IMAGE NOT FOUND",
                        ha="center", va="center")

            ax.set_title(
                f"{item[f'split_{side}']} | "
                f"{item[f'class_{side}']}\n"
                f"{path.name}",
                fontsize=9
            )
            ax.axis("off")

        axes[row_num, 0].set_ylabel(
            f"Pair {start + row_num + 1}\n"
            f"pHash distance: {item.hamming_distance}",
            fontsize=10
        )

    fig.tight_layout()
    filename = output_dir / f"review_{start // pairs_per_page + 1}.png"
    fig.savefig(filename, dpi=130)
    plt.close(fig)
    print("Saved:", filename)

print("\nReview sheets generated:", len(review), "pairs")
print("No dataset images were changed.")
