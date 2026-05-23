"""
PTQ + DSE for CWRU bearing fault detection CNN1D.
Adapted from mpq/our_model/quantize.py — changes:
  - Dataset: CWRU .mat segments (4096 samples, 12kHz drive-end, 0HP)
  - Labels: 0=Normal/Intact, 1=Fault
  - F1 pos_label=1 (Fault is the class of interest)
  - MAC counts updated for input_length=4096
"""

import os
import sys
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import scipy.io
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import mpq_quantize

# ============================================================
# PARAMETERS
# ============================================================

CWRU_DIR     = os.path.join(os.path.dirname(__file__), '..', '..', 'Specimens', 'CWRU')
WINDOW       = 4096
RANDOM_STATE = 42
BATCH_SIZE   = 64
MODEL_NAME   = 'cwru_bearing'

FILE_MAP = {
    'Normal_0.mat': 0, 'Normal_1.mat': 0, 'Normal_2.mat': 0, 'Normal_3.mat': 0,
    'IR007_0.mat': 1, 'IR014_0.mat': 1, 'IR021_0.mat': 1,
    'OR007@6_0.mat': 1, 'OR014@6_0.mat': 1, 'OR021@6_0.mat': 1,
    'B007_0.mat': 1, 'B014_0.mat': 1, 'B021_0.mat': 1,
}

# ============================================================
# DATA LOADING
# ============================================================

def load_dataset():
    X, y = [], []
    for fname, label in FILE_MAP.items():
        fpath = os.path.join(CWRU_DIR, fname)
        if not os.path.exists(fpath):
            print(f"  WARNING: missing {fpath}")
            continue
        mat = scipy.io.loadmat(fpath)
        key = [k for k in mat.keys() if k.endswith('DE_time')][0]
        sig = mat[key].squeeze().astype(np.float32)
        mx = np.max(np.abs(sig))
        if mx > 0:
            sig = sig / mx
        segs = [sig[i:i+WINDOW] for i in range(0, len(sig) - WINDOW, WINDOW)]
        for seg in segs:
            X.append(seg)
            y.append(label)
    X = np.array(X, dtype=np.float32)
    y = np.array(y, dtype=np.int64)
    print(f"Loaded {len(y)} segments — Normal: {(y==0).sum()}, Fault: {(y==1).sum()}")
    return X, y


class WaveformDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X[:, np.newaxis, :], dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.long)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


# ============================================================
# EVALUATION
# ============================================================

@torch.no_grad()
def evaluate(model, loader, device, verbose=False):
    from sklearn.metrics import f1_score, accuracy_score
    model.eval()
    all_preds, all_labels = [], []
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        out = model(x.float())
        if hasattr(out, 'value'):
            out = out.value
        preds = out.argmax(1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(y.cpu().numpy())
    acc = accuracy_score(all_labels, all_preds)
    f1  = f1_score(all_labels, all_preds, pos_label=1, zero_division=0)
    if verbose:
        print(f"    Accuracy: {acc:.4f}  |  F1 (Fault): {f1:.4f}")
    return acc, f1


# ============================================================
# QUANTIZE ONE CONFIG
# ============================================================

def quantize_and_eval(fp_net, bit_widths, cal_loader, test_loader, device):
    layer_mapping = mpq_quantize.create_layer_mapping(bit_widths)
    sign = mpq_quantize.calculate_minimum(cal_loader) >= 0

    quant_net = mpq_quantize.Quant_Model(fp_net, bit_widths, layer_mapping, sign).to(device)

    fp_state = fp_net.state_dict()
    prefixed = {'sequential.' + k: v for k, v in fp_state.items()}
    quant_net.load_state_dict(prefixed, strict=False)

    from brevitas.graph.calibrate import calibration_mode
    quant_net.eval()
    with calibration_mode(quant_net):
        for x, _ in cal_loader:
            quant_net(x.float().to(device))

    acc, f1 = evaluate(quant_net, test_loader, device)
    return acc, f1


# ============================================================
# MAIN
# ============================================================

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--device', default='cpu', choices=['cpu', 'cuda'])
    parser.add_argument('--mode', default='uniform', choices=['uniform', 'dse', 'probe'])
    args = parser.parse_args()
    device = torch.device(args.device)

    torch.manual_seed(0)
    np.random.seed(0)

    pt_path = os.path.join(os.path.dirname(__file__), 'best_model.pt')

    print("\n--- Loading CWRU dataset ---")
    X, y = load_dataset()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE)
    X_train, X_val, y_train, y_val = train_test_split(
        X_train, y_train, test_size=0.125, stratify=y_train, random_state=RANDOM_STATE)
    print(f"Split: train={len(y_train)}, val={len(y_val)}, test={len(y_test)}")

    test_loader = DataLoader(WaveformDataset(X_test, y_test), batch_size=BATCH_SIZE, shuffle=False)
    cal_loader  = DataLoader(WaveformDataset(X_val,  y_val),  batch_size=BATCH_SIZE, shuffle=False)

    sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'our_model'))
    from model import CNN1D
    fp_net = CNN1D().to(device)
    fp_net.load_state_dict(torch.load(pt_path, map_location=device))
    fp_net.eval()
    fp_acc, fp_f1 = evaluate(fp_net, test_loader, device, verbose=True)
    print(f"\nFull-precision — Accuracy: {fp_acc:.4f}  |  F1 (Fault): {fp_f1:.4f}")

    n_layers = sum(1 for m in fp_net.modules() if isinstance(m, (nn.Conv1d, nn.Linear)))
    print(f"Quantizable layers: {n_layers}")

    # Uniform baselines always run
    print("\n--- Uniform precision baselines ---")
    for bits in [8, 4, 2]:
        acc, f1 = quantize_and_eval(fp_net, [bits] * n_layers, cal_loader, test_loader, device)
        print(f"  All-{bits}bit — Accuracy: {acc:.4f}  |  F1 (Fault): {f1:.4f}")

    if args.mode == 'probe':
        print("\n--- Sensitivity probe ---")
        probes = [
            ([2, 2, 2, 2, 8, 8], "2-bit convs, 8-bit FC"),
            ([8, 8, 8, 8, 2, 2], "8-bit convs, 2-bit FC"),
        ]
        for config, label in probes:
            acc, f1 = quantize_and_eval(fp_net, config, cal_loader, test_loader, device)
            print(f"  {label:30s} {config} — Accuracy: {acc:.4f}  |  F1: {f1:.4f}")

    if args.mode == 'dse':
        from itertools import product
        bit_options = [2, 4, 8]
        total = len(bit_options) ** n_layers
        print(f"\n--- DSE: sweeping {total} configurations ---")

        # Output lengths for input_length=4096:
        # L1=1025, L2=513, L3=257, L4=129
        macs = [1*32*64*1025, 32*64*32*513, 64*128*16*257, 128*256*8*129, 256*64, 64*2]
        cpm  = {8: 0.25, 4: 0.125, 2: 0.0625}  # cycles per MAC per bit-width

        results = []
        for i, config in enumerate(product(bit_options, repeat=n_layers)):
            config = list(config)
            acc, f1 = quantize_and_eval(fp_net, config, cal_loader, test_loader, device)
            est_cycles = sum(macs[j] * cpm[config[j]] for j in range(n_layers))
            results.append((config, acc, f1, est_cycles))
            if (i + 1) % 50 == 0 or i == 0:
                print(f"  [{i+1}/{total}] config={config} acc={acc:.4f} f1={f1:.4f} cycles={est_cycles:.0f}")

        results.sort(key=lambda r: r[3])
        print("\n--- Pareto frontier (by F1) ---")
        best_f1 = 0.0
        for cfg, acc, f1, cyc in results:
            if f1 > best_f1:
                best_f1 = f1
                print(f"  config={cfg}  acc={acc:.4f}  f1={f1:.4f}  est_cycles={cyc:.0f}")

        out_dir = os.path.dirname(__file__)
        np.save(os.path.join(out_dir, 'dse_configs.npy'),  np.array([r[0] for r in results]))
        np.save(os.path.join(out_dir, 'dse_accs.npy'),     np.array([r[1] for r in results]))
        np.save(os.path.join(out_dir, 'dse_f1s.npy'),      np.array([r[2] for r in results]))
        np.save(os.path.join(out_dir, 'dse_cycles.npy'),   np.array([r[3] for r in results]))
        print(f"DSE results saved to {out_dir}/")


if __name__ == '__main__':
    main()
