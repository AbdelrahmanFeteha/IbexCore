"""
Train FP32 CNN1D on CWRU bearing fault detection dataset.
Input: 4096-sample segments from 12kHz drive-end vibration .mat files.
Labels: 0 = Normal (Intact), 1 = Fault (IR / OR / Ball).
Saves best checkpoint to mpq/cwru/best_model.pt.
"""

import os
import sys
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, classification_report
import scipy.io

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'our_model'))
from model import CNN1D

# ============================================================
# PARAMETERS
# ============================================================

CWRU_DIR     = os.path.join(os.path.dirname(__file__), '..', '..', 'Specimens', 'CWRU')
WINDOW       = 4096
RANDOM_STATE = 42
BATCH_SIZE   = 64
NUM_EPOCHS   = 50
LR           = 1e-3
DROPOUT      = 0.3

# ============================================================
# DATA LOADING
# ============================================================

# Map filename prefix → label (0=Normal/Intact, 1=Fault)
FILE_MAP = {
    'Normal_0.mat': 0, 'Normal_1.mat': 0, 'Normal_2.mat': 0, 'Normal_3.mat': 0,
    'IR007_0.mat': 1, 'IR014_0.mat': 1, 'IR021_0.mat': 1,
    'OR007@6_0.mat': 1, 'OR014@6_0.mat': 1, 'OR021@6_0.mat': 1,
    'B007_0.mat': 1, 'B014_0.mat': 1, 'B021_0.mat': 1,
}


def load_mat_signal(path):
    mat = scipy.io.loadmat(path)
    key = [k for k in mat.keys() if k.endswith('DE_time')][0]
    signal = mat[key].squeeze().astype(np.float32)
    mx = np.max(np.abs(signal))
    if mx > 0:
        signal = signal / mx
    return signal


def load_dataset():
    X, y = [], []
    for fname, label in FILE_MAP.items():
        fpath = os.path.join(CWRU_DIR, fname)
        if not os.path.exists(fpath):
            print(f"  WARNING: missing {fpath}")
            continue
        sig = load_mat_signal(fpath)
        segs = [sig[i:i+WINDOW] for i in range(0, len(sig) - WINDOW, WINDOW)]
        for seg in segs:
            X.append(seg)
            y.append(label)
    X = np.array(X, dtype=np.float32)
    y = np.array(y, dtype=np.int64)
    print(f"Loaded {len(y)} segments — Normal: {(y==0).sum()}, Fault: {(y==1).sum()}")
    return X, y


class BearingDataset(Dataset):
    def __init__(self, X, y, augment=False):
        self.X = torch.tensor(X[:, np.newaxis, :], dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.long)
        self.augment = augment

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        x = self.X[idx].clone()
        if self.augment:
            noise = torch.randn_like(x) * (x.std() * 0.005)
            x = x + noise
            shift = torch.randint(-int(0.05 * WINDOW), int(0.05 * WINDOW) + 1, (1,)).item()
            x = torch.roll(x, shift, dims=-1)
        return x, self.y[idx]


# ============================================================
# TRAIN / EVAL
# ============================================================

def train_epoch(model, loader, opt, crit, device):
    model.train()
    total_loss, correct, n = 0.0, 0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        opt.zero_grad()
        out = model(x)
        loss = crit(out, y)
        loss.backward()
        opt.step()
        total_loss += loss.item() * len(y)
        correct += (out.argmax(1) == y).sum().item()
        n += len(y)
    return total_loss / n, correct / n


@torch.no_grad()
def evaluate(model, loader, crit, device):
    model.eval()
    total_loss, correct, n = 0.0, 0, 0
    preds, labels = [], []
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        out = model(x)
        loss = crit(out, y)
        p = out.argmax(1)
        total_loss += loss.item() * len(y)
        correct += (p == y).sum().item()
        n += len(y)
        preds.extend(p.cpu().numpy())
        labels.extend(y.cpu().numpy())
    return total_loss / n, correct / n, np.array(preds), np.array(labels)


# ============================================================
# MAIN
# ============================================================

def main():
    device = torch.device('cpu')
    torch.manual_seed(0)
    np.random.seed(0)

    print("--- Loading CWRU dataset ---")
    X, y = load_dataset()
    if len(X) == 0:
        print("ERROR: no data found. Download .mat files to Specimens/CWRU/ first.")
        return

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE)
    X_train, X_val, y_train, y_val = train_test_split(
        X_train, y_train, test_size=0.125, stratify=y_train, random_state=RANDOM_STATE)
    print(f"Split: train={len(y_train)}, val={len(y_val)}, test={len(y_test)}")

    train_ds = BearingDataset(X_train, y_train, augment=True)
    val_ds   = BearingDataset(X_val,   y_val,   augment=False)
    test_ds  = BearingDataset(X_test,  y_test,  augment=False)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False)
    test_loader  = DataLoader(test_ds,  batch_size=BATCH_SIZE, shuffle=False)

    # Class-weighted loss for imbalance
    n0 = (y_train == 0).sum()
    n1 = (y_train == 1).sum()
    n_total = len(y_train)
    w = torch.tensor([n_total / (2 * n0), n_total / (2 * n1)], dtype=torch.float32).to(device)
    crit = nn.CrossEntropyLoss(weight=w)

    model = CNN1D(dropout=DROPOUT).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode='min', factor=0.5, patience=5, min_lr=1e-5)

    out_dir = os.path.dirname(__file__)
    best_f1, best_epoch = 0.0, 0

    print("\n--- Training ---")
    for epoch in range(1, NUM_EPOCHS + 1):
        tr_loss, tr_acc = train_epoch(model, train_loader, opt, crit, device)
        vl_loss, vl_acc, vl_preds, vl_labels = evaluate(model, val_loader, crit, device)
        vl_f1 = f1_score(vl_labels, vl_preds, pos_label=1, zero_division=0)
        sched.step(vl_loss)

        if vl_f1 > best_f1:
            best_f1 = vl_f1
            best_epoch = epoch
            torch.save(model.state_dict(), os.path.join(out_dir, 'best_model.pt'))

        if epoch % 5 == 0 or epoch == 1:
            lr_now = opt.param_groups[0]['lr']
            print(f"  Epoch {epoch:3d}/{NUM_EPOCHS} | "
                  f"Train loss={tr_loss:.4f} acc={tr_acc:.4f} | "
                  f"Val loss={vl_loss:.4f} acc={vl_acc:.4f} f1={vl_f1:.4f} | "
                  f"lr={lr_now:.2e}")

    print(f"\nBest checkpoint: epoch {best_epoch} (val F1={best_f1:.4f})")

    # Test evaluation
    model.load_state_dict(torch.load(os.path.join(out_dir, 'best_model.pt'), map_location='cpu'))
    _, _, test_preds, test_labels = evaluate(model, test_loader, crit, device)
    test_acc = accuracy_score(test_labels, test_preds)
    test_f1  = f1_score(test_labels, test_preds, pos_label=1, zero_division=0)
    print(f"\n--- Test Results ---")
    print(f"  Accuracy: {test_acc:.4f}  |  F1 (Fault): {test_f1:.4f}")
    print(classification_report(test_labels, test_preds, target_names=['Normal', 'Fault']))


if __name__ == '__main__':
    main()
