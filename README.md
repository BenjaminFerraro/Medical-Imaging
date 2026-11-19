# Group 11 — Brain MRI classification

Compares a CNN (PyTorch) against HOG + SVM on the BRISC 2025 dataset.

## Setup (PowerShell)

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Download the dataset from https://www.kaggle.com/datasets/briscdataset/brisc2025 and extract it into `data/`.

The program discovers images recursively and identifies class labels from directory names (glioma, meningioma, pituitary, no tumor). It recognizes `train` / `training` and `test` / `testing` directories. If no official train/test directory is found, it creates a stratified split and saves the manifest. For a published comparison, prefer the official dataset split.

```powershell
python main.py --data data --epochs 15 --batch-size 32
```

To check detected images/classes without training:

```powershell
python main.py --data data --inspect
```

Results are written to `outputs/`, including model checkpoints, CSV metrics, confusion matrices, ROC plots, and a comparison chart.

**Important:** Research/class project only. Not a medical diagnostic tool. Results depend on the actual dataset, hardware and training; none are predetermined.


## Python 3.15 notes
This version uses OpenCV HOG instead of `scikit-image`, which did not provide a compatible wheel in the observed environment. It requires no C++ build tools. Install dependencies using `python -m pip install -r requirements.txt` from the active virtual environment. PyTorch 2.15 supports Python 3.15; if the default install does not enable CUDA on your RTX GPU, follow the official PyTorch installer selector at https://pytorch.org/get-started/locally/ to select an appropriate CUDA wheel. Check with `python -c "import torch; print(torch.__version__, torch.cuda.is_available())"`.
