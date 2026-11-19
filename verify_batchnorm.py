
import torch
import torch_directml
import numpy as np

from pathlib import Path
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score

from main import CNN, MRIDataset, discover, prepare_splits

df = discover(Path("data"))
train, val, test, official = prepare_splits(df, seed=42)

loader = DataLoader(
    MRIDataset(val, size=128),
    batch_size=32,
    shuffle=False,
    num_workers=0
)

device = torch_directml.device()

model = CNN().to(device)

weights = torch.load(
    "outputs_lr0003/cnn.pt",
    map_location="cpu",
    weights_only=True
)

model.load_state_dict(weights)

def evaluate():
    predictions = []
    labels = []

    with torch.no_grad():
        for x, y in loader:
            output = model(x.to(device))
            predictions.extend(
                output.argmax(dim=1).cpu().numpy()
            )
            labels.extend(y.numpy())

    return np.array(labels), np.array(predictions)


print("=== Standard BatchNorm evaluation ===")

model.eval()
y1, p1 = evaluate()

print("Validation accuracy:", accuracy_score(y1, p1))


print("\n=== Batch-statistics evaluation ===")

model.eval()

# Change only BatchNorm layers
for module in model.modules():
    if isinstance(module, torch.nn.BatchNorm2d):
        module.train()

y2, p2 = evaluate()

print("Validation accuracy:", accuracy_score(y2, p2))

print(
    "Prediction disagreements:",
    np.sum(p1 != p2)
)

print("\nTest complete.")
