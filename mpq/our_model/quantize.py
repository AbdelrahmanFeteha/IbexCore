import os
import sys
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import librosa
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split

# Add mpq/ to path so we can import the framework modules
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import mpq_quantize
import configure_ibex

# ============================================================
# PARAMETERS — must match Classifier_1DCNN.py exactly
# ============================================================

SPECIMENS_DIR = os.path.join(os.path.dirname(__file__), '..', '..', 'Specimens', 'Class_sounds')
SAMPLE_RATE   = 22050
NUM_SAMPLES   = 4410
RANDOM_STATE  = 42
BATCH_SIZE    = 64
MODEL_NAME    = 'crack_detection'

# ============================================================
# DATA LOADING — identical split to training script
# ============================================================

def load_dataset():
    X, y = [], []
    for label_name, label_idx in [("Cracked", 0), ("Intact", 1)]:
        folder = os.path.join(SPECIMENS_DIR, label_name)
        for root, dirs, files in os.walk(folder):
            dirs.sort()   # match Windows alphabetical directory traversal order
            for fname in sorted(f for f in files if f.lower().endswith('.wav')):
                fpath = os.path.join(root, fname)
                try:
                    audio, _ = librosa.load(fpath, sr=SAMPLE_RATE, mono=True)
                    if len(audio) < NUM_SAMPLES:
                        audio = np.pad(audio, (0, NUM_SAMPLES - len(audio)))
                    else:
                        audio = audio[:NUM_SAMPLES]
                    X.append(audio)
                    y.append(label_idx)
                except Exception as e:
                    print(f"Warning: could not load {fpath}: {e}")
    X = np.array(X, dtype=np.float32)
    y = np.array(y, dtype=np.int64)
    print(f"Loaded {len(y)} files — Cracked: {(y==0).sum()}, Intact: {(y==1).sum()}")
    return X, y


class WaveformDataset(Dataset):
    def __init__(self, X, y):
        # Add channel dim: (N, 4410) → (N, 1, 4410)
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
    f1  = f1_score(all_labels, all_preds, pos_label=0, zero_division=0)
    if verbose:
        print(f"    Accuracy: {acc:.4f}  |  F1 (Cracked): {f1:.4f}")
    return acc, f1


# ============================================================
# QUANTIZE ONE CONFIG
# ============================================================

def quantize_and_eval(fp_net, bit_widths, cal_loader, test_loader, device):
    """
    Use the framework's Quant_Model to quantize fp_net at the given
    per-layer bit widths, run PTQ calibration, and return accuracy.
    bit_widths: list of ints, one per quantizable layer (Conv1d + Linear)
    """
    layer_mapping = mpq_quantize.create_layer_mapping(bit_widths)
    sign = mpq_quantize.calculate_minimum(cal_loader) >= 0

    quant_net = mpq_quantize.Quant_Model(fp_net, bit_widths, layer_mapping, sign).to(device)

    # Copy pretrained weights into quantized model (quant keys = 'sequential.' + fp keys)
    fp_state = fp_net.state_dict()
    prefixed = {'sequential.' + k: v for k, v in fp_state.items()}
    quant_net.load_state_dict(prefixed, strict=False)

    # PTQ calibration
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
    parser.add_argument('--mode', default='uniform', choices=['uniform', 'dse', 'probe'],
                        help='uniform: 2/4/8-bit baselines | dse: full 3^N sweep | probe: sanity-check configs')
    args = parser.parse_args()
    device = torch.device(args.device)

    torch.manual_seed(0)
    np.random.seed(0)

    pt_path = os.path.join(os.path.dirname(__file__), 'best_model.pt')

    # ----------------------------------------------------------
    # 1. Load dataset with exact same split as training
    # ----------------------------------------------------------
    print("\n--- Loading dataset ---")
    X, y = load_dataset()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train, y_train, test_size=0.125, stratify=y_train, random_state=RANDOM_STATE
    )
    print(f"Split: train={len(y_train)}, val={len(y_val)}, test={len(y_test)}")

    test_loader = DataLoader(WaveformDataset(X_test, y_test),  batch_size=BATCH_SIZE, shuffle=False)
    cal_loader  = DataLoader(WaveformDataset(X_val,  y_val),   batch_size=BATCH_SIZE, shuffle=False)

    # ----------------------------------------------------------
    # 2. Load full-precision model
    # ----------------------------------------------------------
    sys.path.insert(0, os.path.dirname(__file__))
    from model import CNN1D
    fp_net = CNN1D().to(device)
    fp_net.load_state_dict(torch.load(pt_path, map_location=device))
    fp_net.eval()
    fp_acc, fp_f1 = evaluate(fp_net, test_loader, device, verbose=True)
    print(f"\nFull-precision — Accuracy: {fp_acc:.4f}  |  F1 (Cracked): {fp_f1:.4f}")

    # Count quantizable layers (Conv1d + Linear, excluding BatchNorm/ReLU/GAP)
    n_layers = sum(1 for m in fp_net.modules() if isinstance(m, (nn.Conv1d, nn.Linear)))
    print(f"Quantizable layers: {n_layers}")

    # ----------------------------------------------------------
    # 3. Uniform precision baselines
    # ----------------------------------------------------------
    print("\n--- Uniform precision baselines ---")
    for bits in [8, 4, 2]:
        acc, f1 = quantize_and_eval(fp_net, [bits] * n_layers, cal_loader, test_loader, device)
        print(f"  All-{bits}bit — Accuracy: {acc:.4f}  |  F1 (Cracked): {f1:.4f}")

    # ----------------------------------------------------------
    # 4. Sanity probe — isolate which layers cause 2-bit collapse
    # ----------------------------------------------------------
    if args.mode == 'probe':
        print("\n--- Sanity probe ---")
        probes = [
            ([2, 2, 2, 2, 8, 8], "2-bit convs, 8-bit FC"),
            ([8, 8, 8, 8, 2, 2], "8-bit convs, 2-bit FC"),
        ]
        for config, label in probes:
            acc, f1 = quantize_and_eval(fp_net, config, cal_loader, test_loader, device)
            print(f"  {label:30s} {config} — Accuracy: {acc:.4f}  |  F1: {f1:.4f}")

    # ----------------------------------------------------------
    # 5. DSE sweep (optional)
    # ----------------------------------------------------------
    if args.mode == 'dse':
        from itertools import product
        bit_options = [2, 4, 8]
        total = len(bit_options) ** n_layers
        print(f"\n--- DSE: sweeping {total} configurations ---")

        # MACs per layer — used to estimate cycle count
        # conv1: stride=4 → L_out=1103  conv2: stride=2 → L_out=276
        # conv3: stride=2 → L_out=138   conv4: stride=2 → L_out=69
        # fc1: 256→64                   fc2: 64→2
        macs  = [1*32*64*1103, 32*64*32*276, 64*128*16*138, 128*256*8*69, 256*64, 64*2]
        cpm   = {8: 0.25, 4: 0.125, 2: 0.0625}  # cycles per MAC per bit-width

        results = []
        for i, config in enumerate(product(bit_options, repeat=n_layers)):
            config = list(config)
            acc, f1 = quantize_and_eval(fp_net, config, cal_loader, test_loader, device)
            est_cycles = sum(macs[j] * cpm[config[j]] for j in range(n_layers))
            results.append((config, acc, f1, est_cycles))
            if (i + 1) % 50 == 0 or i == 0:
                print(f"  [{i+1}/{total}] config={config} acc={acc:.4f} f1={f1:.4f} cycles={est_cycles:.0f}")

        # Sort by estimated cycles and find Pareto frontier
        results.sort(key=lambda r: r[3])
        print("\n--- Pareto frontier (by F1) ---")
        best_f1 = 0.0
        for cfg, acc, f1, cyc in results:
            if f1 > best_f1:
                best_f1 = f1
                print(f"  config={cfg}  acc={acc:.4f}  f1={f1:.4f}  est_cycles={cyc:.0f}")

        # Save
        out_dir = os.path.dirname(__file__)
        np.save(os.path.join(out_dir, 'dse_configs.npy'),  np.array([r[0] for r in results]))
        np.save(os.path.join(out_dir, 'dse_accs.npy'),     np.array([r[1] for r in results]))
        np.save(os.path.join(out_dir, 'dse_f1s.npy'),      np.array([r[2] for r in results]))
        np.save(os.path.join(out_dir, 'dse_cycles.npy'),   np.array([r[3] for r in results]))
        print(f"DSE results saved.")


if __name__ == '__main__':
    main()
