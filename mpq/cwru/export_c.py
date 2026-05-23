"""
Export quantized CWRU CNN1D to C headers for reference (plain-C) Ibex inference.
Adapted from mpq/our_model/export_c.py — changes:
  - Dataset: CWRU .mat bearing data (4096-sample windows)
  - Output dir: inference_codes/cwru_bearing/original/
  - IN_LEN = 4096
  - Labels: 0=Normal/Intact, 1=Fault

Produces:
  cnn_weights.h       — F1..F4 conv filters, W1..W2 FC weights, B1..B6 biases
  ibex_cnn_params.h   — MV1..MV6 multipliers, SV1..SV6 shifts, SB1..SB6 = 0
  ibex_inputs.h       — quantized test samples (alternating Normal/Fault)
"""

import os
import sys
import copy
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'our_model'))
sys.path.insert(0, os.path.dirname(__file__))

import mpq_quantize
from model import CNN1D
from quantize import load_dataset, WaveformDataset, RANDOM_STATE, BATCH_SIZE


# ============================================================
# BN folding (identical to our_model/export_c.py)
# ============================================================

def fold_bn_into_conv(conv, bn):
    assert conv.out_channels == bn.num_features
    w = conv.weight.detach().clone()
    b = conv.bias.detach().clone() if conv.bias is not None else torch.zeros(conv.out_channels)
    scale = bn.weight.detach() / torch.sqrt(bn.running_var.detach() + bn.eps)
    new_w = w * scale.view(-1, 1, 1)
    new_b = (b - bn.running_mean.detach()) * scale + bn.bias.detach()
    new_conv = nn.Conv1d(conv.in_channels, conv.out_channels, conv.kernel_size[0],
                         stride=conv.stride[0], padding=conv.padding[0], bias=True)
    with torch.no_grad():
        new_conv.weight.copy_(new_w)
        new_conv.bias.copy_(new_b)
    return new_conv


def fold_model(fp_net):
    fp_net = copy.deepcopy(fp_net).eval()
    new_blocks = []
    children = list(fp_net.conv_blocks)
    i = 0
    while i < len(children):
        layer = children[i]
        if isinstance(layer, nn.Conv1d) and i + 1 < len(children) and isinstance(children[i+1], nn.BatchNorm1d):
            new_blocks.append(fold_bn_into_conv(layer, children[i+1]))
            i += 2
        else:
            new_blocks.append(layer)
            i += 1
    fp_net.conv_blocks = nn.Sequential(*new_blocks)
    return fp_net


# ============================================================
# Quant param extraction (identical to our_model/export_c.py)
# ============================================================

def quantize_multiplier(M):
    s = 0
    while M < 0.5:
        M *= 2.0
        s += 1
    q = int(round(M * (1 << 7)))
    if q == (1 << 7):
        q //= 2
        s -= 1
    return int(q), int(s)


def extract_quant_arrays(quant_net, cal_loader):
    int_weights, int_biases, weight_scales, in_act_scales = [], [], [], []
    quant_layers = [m for _, m in quant_net.named_modules()
                    if type(m).__name__ in ('QuantConv1d', 'QuantConv2d', 'QuantLinear')]

    captured_in_scales = {}
    captured_out_scales = []
    hooks = []

    for idx, mod in enumerate(quant_layers):
        def hook(_mod, inputs, _out, idx=idx):
            x = inputs[0]
            if hasattr(x, 'scale'):
                captured_in_scales[idx] = float(x.scale.detach().cpu())
        hooks.append(mod.register_forward_hook(hook))

    for name, m in quant_net.named_modules():
        if type(m).__name__ in ('QuantIdentity', 'QuantReLU'):
            def hook_out(_mod, _inputs, out, name=name):
                if hasattr(out, 'scale'):
                    captured_out_scales.append((name, float(out.scale.detach().cpu())))
            hooks.append(m.register_forward_hook(hook_out))

    quant_net.eval()
    with torch.no_grad():
        for x, _ in cal_loader:
            quant_net(x.float())
            break

    for h in hooks:
        h.remove()

    for idx, sub in enumerate(quant_layers):
        qw = sub.quant_weight()
        w_scale = float(qw.scale.detach().cpu())
        int_w = (qw.value / qw.scale).round().long().detach().cpu().numpy()
        int_weights.append(int_w)
        weight_scales.append(w_scale)
        in_scale = captured_in_scales[idx]
        in_act_scales.append(in_scale)
        if sub.bias is not None:
            int_b = (sub.bias.detach().cpu().numpy() / (w_scale * in_scale)).round().astype(np.int64)
            int_biases.append(int_b)
        else:
            int_biases.append(np.zeros(int_w.shape[0], dtype=np.int64))

    return int_weights, int_biases, weight_scales, in_act_scales, captured_out_scales


# ============================================================
# C array emitters (identical to our_model/export_c.py)
# ============================================================

def emit_array_3d(name, arr):
    d0, d1, d2 = arr.shape
    lines = [f"static const int {name}[{d0}][{d1}][{d2}] = {{"]
    for i in range(d0):
        lines.append("\t{")
        for j in range(d1):
            row = ", ".join(str(int(arr[i, j, k])) for k in range(d2))
            lines.append(f"\t\t{{{row}}}" + ("," if j < d1 - 1 else ""))
        lines.append("\t}" + ("," if i < d0 - 1 else ""))
    lines.append("};")
    return "\n".join(lines)


def emit_array_2d(name, arr):
    d0, d1 = arr.shape
    lines = [f"static const int {name}[{d0}][{d1}] = {{"]
    for i in range(d0):
        row = ", ".join(str(int(arr[i, j])) for j in range(d1))
        lines.append(f"\t{{{row}}}" + ("," if i < d0 - 1 else ""))
    lines.append("};")
    return "\n".join(lines)


def emit_array_1d(name, arr):
    row = ", ".join(str(int(arr[i])) for i in range(len(arr)))
    return f"static const int {name}[{len(arr)}] = {{\n\t{row}\n}};"


# ============================================================
# Main export
# ============================================================

def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--bits', type=int, default=8, choices=[2, 4, 8])
    ap.add_argument('--samples', type=int, default=4)
    ap.add_argument('--out_dir', default=None)
    args = ap.parse_args()

    out_dir = args.out_dir or os.path.join(
        os.path.dirname(__file__), '..', '..',
        'inference_codes', 'cwru_bearing', 'original')
    os.makedirs(out_dir, exist_ok=True)
    out_dir = os.path.abspath(out_dir)
    print(f"Exporting to: {out_dir}")

    torch.manual_seed(0)
    np.random.seed(0)

    print("\nLoading CWRU dataset...")
    X, y = load_dataset()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE)
    X_train, X_val, y_train, y_val = train_test_split(
        X_train, y_train, test_size=0.125, stratify=y_train, random_state=RANDOM_STATE)

    cal_loader = DataLoader(WaveformDataset(X_val, y_val), batch_size=BATCH_SIZE, shuffle=False)

    fp_net = CNN1D()
    pt_path = os.path.join(os.path.dirname(__file__), 'best_model.pt')
    fp_net.load_state_dict(torch.load(pt_path, map_location='cpu'))
    fp_net.eval()

    print("Folding BatchNorm into Conv1d...")
    folded_net = fold_model(fp_net)

    print(f"Building Quant_Model with all-{args.bits}bit weights...")
    bit_widths = [args.bits] * 6
    layer_mapping = mpq_quantize.create_layer_mapping(bit_widths)
    sign = mpq_quantize.calculate_minimum(cal_loader) >= 0
    quant_net = mpq_quantize.Quant_Model(folded_net, bit_widths, layer_mapping, sign)

    fp_state = folded_net.state_dict()
    quant_net.load_state_dict({'sequential.' + k: v for k, v in fp_state.items()}, strict=False)

    print("Calibrating PTQ...")
    from brevitas.graph.calibrate import calibration_mode
    quant_net.eval()
    with calibration_mode(quant_net):
        for x, _ in cal_loader:
            quant_net(x.float())

    print("Extracting integer params...")
    int_weights, int_biases, weight_scales, in_act_scales, out_act_scales = \
        extract_quant_arrays(quant_net, cal_loader)
    assert len(int_weights) == 6

    mul_vals, shift_vals = [], []
    for i in range(6):
        out_scale = in_act_scales[i + 1] if i + 1 < len(in_act_scales) else out_act_scales[-1][1]
        M = (weight_scales[i] * in_act_scales[i]) / out_scale
        q, s = quantize_multiplier(M)
        mul_vals.append(q)
        shift_vals.append(s + 7)
        print(f"  layer {i}: M={M:.6f}  q={q}  shift={s+7}")

    # Reshape for reference kernels: (C_out, C_in, K) → (C_out, K, C_in)
    conv_int_weights = [np.transpose(int_weights[i], (0, 2, 1)).astype(np.int32) for i in range(4)]
    fc_int_weights   = [int_weights[4].astype(np.int32), int_weights[5].astype(np.int32)]
    int_biases       = [b.astype(np.int32) for b in int_biases]

    # Write cnn_weights.h
    print("\nWriting cnn_weights.h...")
    lines = ["#ifndef CNN_WEIGHTS_H", "#define CNN_WEIGHTS_H", ""]
    for i, w in enumerate(conv_int_weights):
        lines.append(emit_array_3d(f"F{i+1}", w))
        lines.append("")
    for i, w in enumerate(fc_int_weights):
        lines.append(emit_array_2d(f"W{i+1}", w))
        lines.append("")
    for i, b in enumerate(int_biases):
        lines.append(emit_array_1d(f"B{i+1}", b))
        lines.append("")
    lines.append("#endif /* CNN_WEIGHTS_H */")
    with open(os.path.join(out_dir, 'cnn_weights.h'), 'w') as f:
        f.write("\n".join(lines))

    # Write ibex_cnn_params.h
    print("Writing ibex_cnn_params.h...")
    with open(os.path.join(out_dir, 'ibex_cnn_params.h'), 'w') as f:
        f.write("#ifndef IBEX_CNN_PARAMS_H\n#define IBEX_CNN_PARAMS_H\n\n")
        for i, m in enumerate(mul_vals):
            f.write(f"#define MV{i+1} {m}\n")
        f.write("\n")
        for i, s in enumerate(shift_vals):
            f.write(f"#define SV{i+1} {s}\n")
        f.write("\n")
        for i in range(6):
            f.write(f"#define SB{i+1} 0\n")
        f.write("\n#endif /* IBEX_CNN_PARAMS_H */\n")

    # Write ibex_inputs.h — alternate Normal/Fault samples
    print(f"Writing ibex_inputs.h ({args.samples} samples)...")
    input_scale = in_act_scales[0]
    L = 4096
    C = 1
    N = args.samples
    normal_idx = np.where(y_test == 0)[0]
    fault_idx  = np.where(y_test == 1)[0]
    pick = []
    for k in range(N):
        pick.append(normal_idx[k // 2] if k % 2 == 0 else fault_idx[k // 2])
    pick = np.array(pick)
    X_sel = X_test[pick]
    y_sel = y_test[pick]
    quantized = np.clip(np.round(X_sel / input_scale), -128, 127).astype(np.int32)

    with open(os.path.join(out_dir, 'ibex_inputs.h'), 'w') as f:
        f.write("#ifndef IBEX_INPUTS_H\n#define IBEX_INPUTS_H\n\n")
        f.write(f"#define NUM_SAMPLES {N}\n")
        f.write(f"#define IN_LEN {L}\n\n")
        f.write(f"// Labels (0=Normal, 1=Fault): " +
                ", ".join(str(int(v)) for v in y_sel) + "\n")
        f.write(f"static const int input[{L}][{C}][{N}] = {{\n")
        for l in range(L):
            f.write("\t{")
            f.write("{")
            for n in range(N):
                f.write(str(int(quantized[n, l])))
                if n != N - 1:
                    f.write(", ")
            f.write("}")
            f.write("}" + ("," if l != L - 1 else "") + "\n")
        f.write("};\n\n")
        f.write(f"static const int labels[{N}] = {{")
        f.write(", ".join(str(int(v)) for v in y_sel))
        f.write("};\n\n#endif /* IBEX_INPUTS_H */\n")

    print(f"\nDone. Wrote to {out_dir}/")


if __name__ == '__main__':
    main()
