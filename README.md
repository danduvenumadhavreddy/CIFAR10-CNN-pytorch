# CIFAR10-CNN-pytorch
A from-scratch **Convolutional Neural Network (CNN)** in **PyTorch** that classifies the **CIFAR-10** dataset (60,000 32×32 RGB images, 10 classes). Reaches **74.71% test accuracy** after 10 epochs.

---

## Quick Facts

| Item | Value |
|---|---|
| Framework | PyTorch + torchvision |
| Dataset | CIFAR-10 (50k train / 10k test) |
| Input | 3 × 32 × 32 (RGB) |
| Output | 10 logits (one per class) |
| Loss | `CrossEntropyLoss` |
| Optimizer | `Adam` (default lr = 1e-3) |
| Batch size | 64 (train shuffled, test not) |
| Epochs | 10 |
| Total params | ~620K |
| Final train loss | 0.1135 |
| **Test accuracy** | **74.71%** |

**Classes:** airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck

---

## Project Structure

```
CNN_CIFAR10/
├── CNN_for_CIFAR10.ipynb          # model, training, evaluation
├── CIFAR10_dataset/
│   └── cifar-10-batches-py/
│       ├── data_batch_1 … data_batch_5   # 5 × 10,000 training images
│       ├── test_batch                    # 10,000 test images
│       ├── batches.meta                  # class names (label_names)
│       └── readme.html                   # official dataset notes
└── README.md
```

**Dataset terms**
- `data_batch_1…5` → training split (pickled dicts: `data`, `labels`).
- `test_batch` → held-out test split.
- `batches.meta` → metadata file holding the 10 class names in label-index order.
- Dataset is auto-downloaded by `torchvision` if missing (`download=True`).

---

## Architecture

**Mnemonic: CRP × 3 → Flatten → FC**
(**C**onv → **R**eLU → **P**ool, three times, then fully connected)

| # | Layer | Output shape | Params |
|---|---|---|---|
| 1 | Conv2d(3→32, k=3, pad=1) + ReLU | 32×32×32 | 896 |
| 2 | MaxPool2d(2, 2) | 32×16×16 | 0 |
| 3 | Conv2d(32→64, k=3, pad=1) + ReLU | 64×16×16 | 18,496 |
| 4 | MaxPool2d(2, 2) | 64×8×8 | 0 |
| 5 | Conv2d(64→128, k=3, pad=1) + ReLU | 128×8×8 | 73,856 |
| 6 | MaxPool2d(2, 2) | 128×4×4 | 0 |
| 7 | Flatten | 2048 | 0 |
| 8 | Linear(2048→256) + ReLU | 256 | 524,544 |
| 9 | Linear(256→10) | 10 | 2,570 |

**Key terms**
- **`padding=1` with `k=3`** → "same" padding; conv preserves spatial size, only pooling shrinks it.
- **MaxPool(2, 2)** → kernel 2, stride 2; each pool halves H and W (32 → 16 → 8 → 4).
- **Channel doubling** (32 → 64 → 128) → deeper layers learn richer features at lower resolution.
- **Flatten size** = 4 × 4 × 128 = 2048 → must match the first `Linear` input.
- **Logits** → raw scores; `CrossEntropyLoss` applies log-softmax internally (no softmax in `forward`).

---

## Pipeline

1. **Transform:** `ToTensor()` (pixels → [0, 1]) → `Normalize(mean=0.5, std=0.5)` per channel (→ [-1, 1]).
2. **Load:** `CIFAR10` datasets → `DataLoader` (batch 64).
3. **Model:** `CNN` class (`conv_layers` + `fc_layers`).
4. **Train:** loop over epochs and batches.
5. **Evaluate:** `model.eval()` + `torch.no_grad()` → argmax → accuracy.

### Training step mnemonic: **ZFLBS**
**Z**ero grad → **F**orward → **L**oss → **B**ackward → **S**tep

```python
optimizer.zero_grad()              # Z: clear old gradients
output = model(images)             # F: forward pass
loss = criterion(output, labels)   # L: compute loss
loss.backward()                    # B: backpropagation
optimizer.step()                   # S: update weights
```

### Evaluation
- `model.eval()` → switches layers like Dropout/BatchNorm to inference mode (none used here, but good practice).
- `torch.no_grad()` → disables gradient tracking (faster, less memory).
- `torch.max(outputs, 1)` → index of highest logit = predicted class.

---

## Results

| Epoch | Train loss |
|---|---|
| 1 | 0.7556 |
| 2 | 0.6322 |
| 3 | 0.5293 |
| 4 | 0.4282 |
| 5 | 0.3469 |
| 6 | 0.2791 |
| 7 | 0.2118 |
| 8 | 0.1725 |
| 9 | 0.1350 |
| 10 | 0.1135 |

**Test accuracy: 74.71%**

### Observation: overfitting
Train loss keeps falling to ~0.11 while test accuracy plateaus at ~75%. This **generalization gap** means the model is **memorizing** the training set.

---

## Possible Improvements

| Technique | Why it helps |
|---|---|
| **Data augmentation** (random crop, horizontal flip) | More varied training data → better generalization |
| **Dropout** (before FC layers) | Regularizes the large 2048→256 layer |
| **Batch Normalization** | Stabilizes and speeds up training |
| **LR scheduler** (StepLR / Cosine) | Finer convergence late in training |
| **Weight decay** (`AdamW`) | L2-style regularization |
| **Validation split + early stopping** | Stop before overfitting sets in |
| **Deeper / residual network** (ResNet-style) | Higher capacity with stable gradients |
| **GPU** (`.to(device)`) | Much faster training |

---

## Getting Started

```bash
git clone https://github.com/danduvenumadhavreddy/CIFAR10-CNN-pytorch.git
cd cifar10-cnn-pytorch/CNN_CIFAR10
pip install torch torchvision jupyter
jupyter notebook CNN_for_CIFAR10.ipynb
```

## Requirements

- Python 3.9+
- `torch`, `torchvision`
- `jupyter` (to run the notebook)


