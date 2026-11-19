
import numpy as np
import torch
import torch_directml

from pathlib import Path
from torch.utils.data import DataLoader

from main import CNN, MRIDataset, discover, prepare_splits, predict_cnn
from sklearn.metrics import accuracy_score

# Load the exact validation partition used during training
df = discover(Path("data"))
train, val, test, official = prepare_splits(df, seed=42)

print(f"Validation images: {len(val)}")
print(f"Official train/test split: {official}")

checkpoint_path = Path("outputs_lr0003/cnn.pt")

if not checkpoint_path.exists():
    raise FileNotFoundError(f"Checkpoint missing: {checkpoint_path}")

# We saved the weights as CPU tensors
weights = torch.load(
    checkpoint_path,
    map_location="cpu",
    weights_only=True
)

loader = DataLoader(
    MRIDataset(val, size=128),
    batch_size=32,
    shuffle=False,
    num_workers=0
)

def evaluate_on(device, label):
    model = CNN().to(device)
    model.load_state_dict(weights)
    model.eval()

    y, probabilities = predict_cnn(model, loader, device)
    accuracy = accuracy_score(y, probabilities.argmax(axis=1))

    print(f"{label}: {accuracy:.4%}")
    return y, probabilities

print("\n=== DirectML consistency test ===")

dml = torch_directml.device()

y1, p1 = evaluate_on(dml, "DirectML run 1")
y2, p2 = evaluate_on(dml, "DirectML run 2")

print(
    "Max probability difference:",
    np.max(np.abs(p1 - p2))
)

print(
    "Prediction disagreements:",
    np.sum(p1.argmax(axis=1) != p2.argmax(axis=1))
)

print("\n=== CPU comparison ===")

yc, pc = evaluate_on(torch.device("cpu"), "CPU run")

print(
    "DirectML vs CPU disagreements:",
    np.sum(p1.argmax(axis=1) != pc.argmax(axis=1))
)

print(
    "Max DirectML vs CPU probability difference:",
    np.max(np.abs(p1 - pc))
)

print("\nVerification complete.")
