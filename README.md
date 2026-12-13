# NeuroVision — Brain Tumor Detection and Diagnosis in Medical Imaging Using Deep Learning

**Educational research prototype only. Not a clinical diagnostic or screening system.** The implemented task is 2D MRI image classification, not tumor segmentation, histology, grading, treatment advice or patient diagnosis. Synthetic images are artificial patterns, not medical scans.

## 1. Quick start on Windows

1. Install Python 3.11 (https://www.python.org/downloads/) and VS Code (https://code.visualstudio.com/). Tick Add Python to PATH when installing.
2. Extract the entire ZIP to a writable directory. Open the `brain_tumor_dl` folder in VS Code.
3. Double-click `setup_windows.bat`, then `run_app.bat`. Alternatively use these commands in the VS Code PowerShell terminal (no activation required):

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1
```

4. Open http://localhost:8501. Choose Synthetic demonstration. Select a test class and sample, click Analyze image. Open Evaluation dashboard to inspect the metrics. The included model is ready for offline inference after dependency installation; no real dataset download is needed for the demo.
5. Stop the server with Ctrl+C in the terminal. If port 8501 is busy, append `--server.port 8502` and visit http://localhost:8502.

Linux/macOS equivalent:

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m streamlit run app.py --server.address 127.0.0.1
```

CPU works; GPU optional (CUDA-enabled PyTorch installation may be needed separately). 8 GB RAM recommended, allow several GB of free disk space for dependencies and real dataset. Initial setup and real dataset download require internet. No API charges.

## 2. Obtain real MRI images

Public dataset: Masoud Nickparvar, Brain Tumor MRI Dataset (7,023 labeled images at source): https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset . See publisher terms and attribution before redistributing. The real images are NOT bundled: network DNS failed in the build environment. No real-image results are claimed.

Automatic download (requires internet; Kaggle authentication may be required by the provider):

```powershell
.\.venv\Scripts\python.exe prepare_data.py --dataset real
```

If the automatic download fails, sign into Kaggle if prompted, download the dataset ZIP manually, extract it, and pass its extracted folder path:

```powershell
.\.venv\Scripts\python.exe prepare_data.py --dataset real --source "C:\Users\YourName\Downloads\brain-tumor-mri-dataset"
```

Expected dataset layout after import (case-sensitive class names on Linux):

```text
data/real/
  Training/
    glioma/ meningioma/ notumor/ pituitary/
  Testing/
    glioma/ meningioma/ notumor/ pituitary/
```

The script accepts an extracted folder containing these folders directly or nested. To use a different version or replace a partially copied dataset, move `data/real` elsewhere and rerun the import. Do not use identifiable patient images. The code removes exact matches after grayscale resizing, prioritizing test then validation then train. If duplicate images have conflicting labels, it logs their count and skips subsequent copies; review source labels before research use. Near-duplicates and patient overlap can remain, so the image-level benchmark is not an independent patient-level evaluation.

## 3. Train and evaluate the real model

```powershell
.\.venv\Scripts\python.exe train.py --dataset real --epochs 20 --batch-size 32 --lr 0.001
.\.venv\Scripts\python.exe evaluate.py --dataset real
```

Training chooses the lowest validation loss checkpoint. The original publisher test split is reserved for evaluation, except duplicate filtering. A stratified 15% validation split is drawn from the remaining training images. The training script prints counts and writes a reproducible split manifest. To reduce memory use, set `--batch-size 8`; to force CPU, use `--device cpu`; to use more CPU threads, add `--threads 4`. Restart Streamlit after training, choose Real MRI research model and analyze a dataset sample or de-identified research upload (PNG/JPG). No upload option is offered for the synthetic model.

For offline retraining:

```powershell
.\.venv\Scripts\python.exe prepare_data.py --dataset synthetic
.\.venv\Scripts\python.exe train.py --dataset synthetic --epochs 10
.\.venv\Scripts\python.exe evaluate.py --dataset synthetic
```

Regeneration uses a fixed seed and overwrites the generated PNGs. Always rerun evaluate.py after training, otherwise existing test metrics may describe an older checkpoint. Run `python -m pytest -q` through your virtual environment to verify the included demo.

## 4. Command line prediction

```powershell
.\.venv\Scripts\python.exe predict.py data/synthetic/Testing/glioma/000.png --output demo.png
.\.venv\Scripts\python.exe predict.py "C:\path\research_slice.png" --dataset real --output result.png
```

The CLI prints class scores and saves the Grad-CAM overlay. Synthetic mode accepts only bundled dataset paths. Real mode requires a real checkpoint. Do not load untrusted checkpoint files. No cloud API is used. The UI is bound to localhost by the launcher.

## 5. Architecture — what, why and how

Input: a single 2D PNG/JPEG MRI image; grayscale conversion, resize to 96 × 96 and scale intensities to [0,1]. Training uses random horizontal flips and brightness scaling only on training data. This resizing is a simplified research preprocessing choice, not a medical imaging standard.

```text
96×96×1 input
    -> Conv2d 16 + BatchNorm + ReLU + MaxPool -> 48×48×16
    -> Conv2d 32 + BatchNorm + ReLU + MaxPool -> 24×24×32
    -> Conv2d 64 + BatchNorm + ReLU + MaxPool -> 12×12×64
    -> Conv2d 64 + BatchNorm + ReLU           -> 12×12×64
    -> Adaptive average pool 4×4 -> flatten 1024
    -> Dense 64 + ReLU + Dropout 0.2
    -> Dense 4 logits -> Softmax at inference
    -> Class scores + Grad-CAM heatmap
```

CNN: learns image patterns through trainable filters. BatchNorm stabilizes intermediate activations. ReLU supplies nonlinearity. Pooling reduces spatial dimensions. Dropout reduces overfitting. Cross-entropy compares predicted logits with the known training labels; AdamW updates model weights. Grad-CAM averages gradients of the predicted class with respect to final convolutional features, weights the activations, applies ReLU and interpolates the heatmap. It is an explanation of model behavior, NOT a segmentation mask or clinical finding.

Four dataset classes (fixed order): glioma, meningioma, notumor, pituitary. A no-tumor model prediction cannot rule out disease. Scores are uncalibrated softmax values, not probabilities that a patient has cancer. The 65% low-score UI warning is illustrative only.

## 6. Files

- `app.py`: Streamlit dashboard, sample selection, real-model upload, class scores, overlay, JSON export, evaluation charts.
- `prepare_data.py`: deterministic synthetic generation, KaggleHub downloader and manual import.
- `train.py`: CPU/GPU training, validation and best checkpoint selection.
- `evaluate.py`: held-out accuracy, macro F1, macro one-vs-rest ROC AUC, binary tumor sensitivity/specificity, confusion matrix and per-image CSV.
- `predict.py`: CLI inference and saved Grad-CAM figure.
- `brainai/`: model, preprocessing, split handling and inference.
- `data/synthetic/`: 760 generated PNG files (480 training, 120 validation, 160 testing), balanced across the four artificial labels.
- `artifacts/synthetic/`: model.pt, history.csv, split_manifest.csv, metrics.json, predictions.csv, confusion_matrix.png, gradcam_example.png.
- `tests/`: six automated tests.
- `VERIFICATION.txt`: verified results and limitations.

## 7. Measured synthetic benchmark

10 training epochs; checkpoint selected at epoch 9 by validation loss. 160 held-out synthetic patterns, 159 correctly classified. Accuracy 99.375%, macro F1 99.3749%, macro one-vs-rest ROC AUC 1.0, binary tumor sensitivity and specificity 100% on artificial labels. These high numbers reflect deliberately distinguishable synthetic patterns; they do not imply real MRI performance or clinical suitability. See metrics.json and confusion_matrix.png for the measured results.

Accuracy = correct / all. Macro F1 = average of per-class harmonic means of precision and recall. Sensitivity = TP/(TP+FN) for tumor-labelled vs no-tumor-labelled images. Specificity = TN/(TN+FP). AUC measures ranking over decision thresholds.

## 8. Verification and troubleshooting

Core training, evaluation, CLI inference, real-dataset folder import with fixtures and six unit tests passed. Streamlit is not installed in the build environment and cannot be downloaded there; its source was syntax-checked but browser execution was not verified. The real downloader is also untested against the live provider. Install dependencies locally and use the launcher. If `py -3.11` fails, install Python 3.11. If pip fails, check network/proxy and try a clean virtual environment. If real model is absent in the sidebar, verify `artifacts/real/model.pt` exists and restart Streamlit. For image file errors use an ordinary PNG or JPG. DICOM/NIfTI volumes are not supported.

## 9. Research extensions

Use patient-level split IDs, deduplicate near-identical scans, compare with transfer-learning baselines, calibrate scores, validate on a separate institution, test robustness across acquisition settings and add segmentation with independently annotated masks. A clinically deployable model would require appropriate clinical and regulatory validation; this package does not provide it.

References: public Kaggle dataset above; Grad-CAM: Selvaraju et al., https://arxiv.org/abs/1610.02391 ; PyTorch https://pytorch.org/ ; Streamlit https://streamlit.io/ .
