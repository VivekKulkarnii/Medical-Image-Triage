# Post-Demonstration Cleanup & Deletion Guide

## 1. Project Folder (Code, Datasets, Splits, Checkpoints, Outputs)
Delete the entire project directory:
- `d:\Coding\Projects\Mini_Project_Final`

This single folder contains:
- **Source code & app:** `src\`, `tests\`, `app.py`, `README.md`, `REPORT.md`, `requirements.txt`
- **Datasets:** `data\chest_xray\`, `data\tb_chest_xray\`, `data\ham10000\`, `data\sample_*\`
- **Reproducible splits:** `splits\` (`pneumonia`, `tb`, `skin`)
- **Trained checkpoints:** `checkpoints\` (`densenet121_best.pt`, `tb_densenet121_best.pt`, `skin_densenet121_best.pt`)
- **Evaluation plots & reports:** `outputs\` (`pneumonia`, `tb`, `skin`)
- **Test cache:** `.pytest_cache\`

## 2. pip Download & Wheel Cache (~2.93 GB)
Safe to clear anytime without affecting installed packages:
```powershell
pip cache purge
```
Or manually delete:
- `C:\Users\Vivek\AppData\Local\pip\Cache`

## 3. Pretrained Model Weights Cache (~30–100 MB)
`torchvision` downloads ImageNet weights (`DenseNet-121` / `ResNet-50` / `EfficientNet-B0`) here:
- `C:\Users\Vivek\.cache\torch`

## 4. Streamlit Local Cache / Config (if created)
- `C:\Users\Vivek\.streamlit`

## 5. Installed Python Packages (~4.82 GB)
- **Option A — Uninstall only the packages installed for this project** (keeps `pandas`, `scikit-learn`, `pytest`, etc.):
  ```powershell
  pip uninstall -y torch torchvision grad-cam ttach streamlit matplotlib seaborn opencv-python-headless kaggle
  ```
- **Option B — Remove all user-installed Python 3.15 packages and scripts:**
  - `C:\Users\Vivek\AppData\Roaming\Python\Python315\site-packages`
  - `C:\Users\Vivek\AppData\Roaming\Python\Python315\Scripts`

## 6. Kaggle API Token (Optional)
If you created `kaggle.json` only for this project:
- `C:\Users\Vivek\.kaggle\kaggle.json`
