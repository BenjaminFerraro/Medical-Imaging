
from pathlib import Path
import pandas as pd
import cv2
import matplotlib.pyplot as plt

OUT = Path("outputs_clean_extended")

cnn = pd.read_csv(OUT / "cnn_predictions.csv")
svm = pd.read_csv(OUT / "hog_svm_predictions.csv")

# Label 1 = meningioma
# Label 3 = no tumour

cnn_errors = cnn[
    (cnn["actual"] == 1) &
    (cnn["predicted"] == 3)
].copy()

svm_errors = svm[
    (svm["actual"] == 1) &
    (svm["predicted"] == 3)
].copy()

cnn_paths = set(cnn_errors["path"])
svm_paths = set(svm_errors["path"])

both = sorted(cnn_paths & svm_paths)

print("CNN meningioma -> no tumour:", len(cnn_paths))
print("SVM meningioma -> no tumour:", len(svm_paths))
print("Misclassified by BOTH:", len(both))
print("CNN only:", len(cnn_paths - svm_paths))
print("SVM only:", len(svm_paths - cnn_paths))

# Create a comparison sheet of shared errors
sample = both[:20]

if sample:
    fig, axes = plt.subplots(
        4, 5, figsize=(15, 12)
    )

    for ax in axes.flat:
        ax.axis("off")

    for ax, path in zip(axes.flat, sample):
        image = cv2.imread(
            path, cv2.IMREAD_GRAYSCALE
        )

        if image is not None:
            ax.imshow(image, cmap="gray")
            ax.set_title(
                Path(path).name,
                fontsize=7
            )

    plt.suptitle(
        "Meningioma images classified as no tumour by BOTH models",
        fontsize=13
    )
    plt.tight_layout()

    output = OUT / "shared_meningioma_errors.png"
    plt.savefig(output, dpi=160)
    plt.close()

    print("Saved comparison sheet:", output)

print("Analysis complete.")
