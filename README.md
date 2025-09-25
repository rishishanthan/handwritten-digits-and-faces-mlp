# Handwritten Digits & Faces — 1-Hidden-Layer MLP (From Scratch)

This repository implements a **1-hidden-layer neural network (multilayer perceptron)** completely **from scratch** using Python, NumPy, and SciPy.  
The model is trained and evaluated on two benchmark tasks:

- **MNIST handwritten digits** (10-class classification).  
- **CelebA subset** — faces with and without glasses (binary classification).  

In addition to the shallow MLP, the repository includes **deeper MLP** and **CNN baselines**, allowing for clear comparisons in terms of **accuracy** and **training time**.

---

## ✨ Key Features
- **From-scratch neural network** — forward pass, backpropagation, gradient computation, and L2 regularization.
- **Hyperparameter tuning** — number of hidden units and regularization strength λ are selected via validation accuracy.
- **Optimization** — uses **conjugate gradient descent** (`scipy.optimize.minimize(method="CG")`).
- **Portable training scripts** — easily reproducible on MNIST and CelebA.
- **Baselines included** — deeper MLP and CNN implementations for fair comparison.
- **Saved weights** (`params.pickle`) — includes learned weights, selected features, hidden units, and λ for reuse.

---

---

## 📊 Datasets
### MNIST
- 28×28 grayscale digit images (10 classes).
- Training split: **50k train / 10k validation / 10k test**.
- Preprocessing: pixel values scaled to [0,1], constant features removed.

### CelebA Subset
- Aligned and cropped face images.
- Binary task: **glasses** vs **no-glasses**.
- Preprocessing: flattened vectors normalized to [0,1].

---

## ⚙️ Methods

### Architecture
- Input layer → Hidden layer (m units, tuned) → Output layer
- Activation: **sigmoid** for both hidden and output layers
- Loss: **negative log likelihood**
- Regularization: **L2 penalty** on weights
- Optimizer: **Conjugate Gradient (CG)** via SciPy

### Implemented Functions
- `preprocess()` — splits data into train/validation/test, removes constant features
- `sigmoid(x)` — numerically stable logistic function
- `nnObjFunction(params, *args)` — computes loss and gradient (with L2 penalty)
- `nnPredict(w1, w2, data)` — forward pass, returns predicted labels
- `initializeWeights(in_units, out_units)` — randomized small weights

### Hyperparameter Tuning
- Hidden units: **{4, 8, 12, 16, 20}**
- λ (L2 regularization): **{0, 5, 10, 20, 30, 40, 50, 60}**
- Selection criterion: **validation accuracy**

### Baselines
- **Deep MLP**: two hidden layers (larger capacity).
- **CNN**: convolutional layers for MNIST, leveraging spatial features.

---

## ✅ Results Summary
- **MNIST (1-hidden MLP)**: ~**95% test accuracy** with tuned hyperparameters.
- **CelebA (glasses)**: ~**85% test accuracy**.
- **Deep MLP**: higher accuracy than shallow MLP at the cost of more training time.
- **CNN**: best accuracy overall on MNIST, leveraging convolutional filters.

See `reports/report.pdf` for:
- Validation curves (λ vs accuracy, hidden units vs training time).
- Confusion matrices (MNIST 10×10, CelebA 2×2).
- Training time and accuracy comparisons across MLP, deep MLP, and CNN.

---

## 🚀 Usage

### 1) Install dependencies
```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2) Run shallow MLP on MNIST
python src/nnScript.py
# trains MLP, prints accuracy, saves params.pickle

### 3) Run shallow MLP on CelebA
python src/facennScript.py

### 4) Run baselines
python src/deepnnScript.py
python src/cnnScript.py
