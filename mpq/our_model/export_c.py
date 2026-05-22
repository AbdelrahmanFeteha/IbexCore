"""
Export quantized CNN1D model to C headers for Ibex inference.

Produces three files in inference_codes/crack_detection/original/:
  - cnn_weights.h        (F1..F4 conv filters, W1..W2 FC weights, B1..B6 biases)
  - ibex_cnn_params.h    (MV1..MV6 multipliers, SV1..SV6 shifts, SB1..SB6 = 0)
  - ibex_inputs.h        (a handful of int8 quantized test samples)

This is for the REFERENCE C kernels (conv1d.h, fully_connected.h) — unpacked
layout, no per-channel bias shifts, no 4-lane MAC packing. Phase 2 (later)
will produce a packed export for the optimized custom-MAC kernels.

Key step: BatchNorm1d is folded into the preceding Conv1d so the C code only
has to evaluate Conv1d → ReLU → Conv1d → ReLU → ... → GAP → Linear → ... .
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
sys.path.insert(0, os.path.dirname(__file__))

import mpq_quantize
from model import CNN1D
from quantize import load_dataset, WaveformDataset, RANDOM_STATE, BATCH_SIZE


# ============================================================
# BN-folding
# ============================================================

def fold_bn_into_conv(conv: nn.Conv1d, bn: nn.BatchNorm1d) -> nn.Conv1d:
    """
    Given Conv1d -> BatchNorm1d (both in eval mode), return a new Conv1d
    whose weight/bias absorb BN's affine + running stats so the BN can be
    deleted from the graph.

        scale = gamma / sqrt(var + eps)
        new_w = w * scale[:, None, None]
        new_b = (b - mean) * scale + beta
    """
    assert conv.out_channels == bn.num_features
    w = conv.weight.detach().clone()
    b = conv.bias.detach().clone() if conv.bias is not None else torch.zeros(conv.out_channels)

    gamma = bn.weight.detach().clone()
    beta = bn.bias.detach().clone()
    mean = bn.running_mean.detach().clone()
    var = bn.running_var.detach().clone()
    eps = bn.eps
    scale = gamma / torch.sqrt(var + eps)

    new_w = w * scale.view(-1, 1, 1)
    new_b = (b - mean) * scale + beta

    new_conv = nn.Conv1d(
        in_channels=conv.in_channels,
        out_channels=conv.out_channels,
        kernel_size=conv.kernel_size[0],
        stride=conv.stride[0],
        padding=conv.padding[0],
        groups=conv.groups,
        bias=True,
    )
    with torch.no_grad():
        new_conv.weight.copy_(new_w)
        new_conv.bias.copy_(new_b)
    return new_conv


def fold_model(fp_net: CNN1D) -> nn.Module:
    """
    Return a copy of fp_net with BatchNorm1d folded into preceding Conv1d.
    Resulting Sequential blocks look like: Conv1d -> ReLU -> Conv1d -> ReLU -> ...
    """
    fp_net = copy.deepcopy(fp_net).eval()

    # Rebuild conv_blocks without BN
    new_blocks = []
    children = list(fp_net.conv_blocks)
    i = 0
    while i < len(children):
        layer = children[i]
        if isinstance(layer, nn.Conv1d) and i + 1 < len(children) and isinstance(children[i+1], nn.BatchNorm1d):
            folded = fold_bn_into_conv(layer, children[i+1])
            new_blocks.append(folded)
            i += 2
        else:
            new_blocks.append(layer)
            i += 1
    fp_net.conv_blocks = nn.Sequential(*new_blocks)
    return fp_net


# ============================================================
# Extract Brevitas integer params + per-layer mul/shift
# ============================================================

def quantize_multiplier(M: float):
    """Convert float multiplier in (0, 1] to (q7.0, right_shift)."""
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
    """
    Run a forward pass with hooks to capture per-layer input scales, then
    extract:
       int_weights[L]  — int per quantizable layer (Conv1d/Linear)
       int_biases[L]   — int32 per layer
       weight_scales[L] — float scalar per layer
       in_act_scales[L] — float scalar per layer (scale of activation feeding the layer)
       out_act_scales[L] — float scalar per layer (scale of activation produced after ReLU/Identity)
       input_scale     — scale of the very first QuantIdentity (model input)
    """
    int_weights, int_biases = [], []
    weight_scales, in_act_scales = [], []

    # Order of QuantConv1d / QuantLinear modules in network order
    quant_layers = []
    for _, m in quant_net.named_modules():
        if type(m).__name__ in ('QuantConv1d', 'QuantConv2d', 'QuantLinear'):
            quant_layers.append(m)

    # Hook each quant layer to capture its input QuantTensor's scale
    captured_in_scales = {}
    hooks = []
    for idx, mod in enumerate(quant_layers):
        def hook(_mod, inputs, _out, idx=idx):
            x = inputs[0]
            if hasattr(x, 'scale'):
                captured_in_scales[idx] = float(x.scale.detach().cpu())
        hooks.append(mod.register_forward_hook(hook))

    # Also hook every QuantIdentity / QuantReLU to capture their *output* scale —
    # these mark the activation grid that the next layer's input lives on.
    captured_out_scales = []  # in walk order
    for name, m in quant_net.named_modules():
        if type(m).__name__ in ('QuantIdentity', 'QuantReLU'):
            def hook_out(_mod, _inputs, out, name=name):
                if hasattr(out, 'scale'):
                    captured_out_scales.append((name, float(out.scale.detach().cpu())))
            hooks.append(m.register_forward_hook(hook_out))

    # Run a single forward pass in eval mode
    quant_net.eval()
    with torch.no_grad():
        for x, _ in cal_loader:
            quant_net(x.float())
            break

    for h in hooks:
        h.remove()

    # Now extract weights, compute int_bias = round(bias / (w_scale * in_scale))
    for idx, sub in enumerate(quant_layers):
        qw = sub.quant_weight()
        w_scale = float(qw.scale.detach().cpu())
        int_w = (qw.value / qw.scale).round().long().detach().cpu().numpy()
        int_weights.append(int_w)
        weight_scales.append(w_scale)

        in_scale = captured_in_scales[idx]
        in_act_scales.append(in_scale)

        if sub.bias is not None:
            bias_scale = w_scale * in_scale
            int_b = (sub.bias.detach().cpu().numpy() / bias_scale).round().astype(np.int64)
            int_biases.append(int_b)
        else:
            int_biases.append(np.zeros(int_w.shape[0], dtype=np.int64))

    return int_weights, int_biases, weight_scales, in_act_scales, captured_out_scales


# ============================================================
# Format C arrays
# ============================================================

def emit_array_3d(name, arr):
    """arr shape: [D0][D1][D2]"""
    d0, d1, d2 = arr.shape
    lines = [f"static const int {name}[{d0}][{d1}][{d2}] = {{"]
    for i in range(d0):
        lines.append("\t{")
        for j in range(d1):
            row = ", ".join(str(int(arr[i, j, k])) for k in range(d2))
            comma = "," if j < d1 - 1 else ""
            lines.append(f"\t\t{{{row}}}{comma}")
        comma = "," if i < d0 - 1 else ""
        lines.append(f"\t}}{comma}")
    lines.append("};")
    return "\n".join(lines)


def emit_array_2d(name, arr):
    d0, d1 = arr.shape
    lines = [f"static const int {name}[{d0}][{d1}] = {{"]
    for i in range(d0):
        row = ", ".join(str(int(arr[i, j])) for j in range(d1))
        comma = "," if i < d0 - 1 else ""
        lines.append(f"\t{{{row}}}{comma}")
    lines.append("};")
    return "\n".join(lines)


def emit_array_1d(name, arr):
    n = arr.shape[0]
    row = ", ".join(str(int(arr[i])) for i in range(n))
    return f"static const int {name}[{n}] = {{\n\t{row}\n}};"


# ============================================================
# Main export
# ============================================================

def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--bits', type=int, default=8, choices=[2, 4, 8],
                    help='Uniform bit-width for all 6 quantizable layers')
    ap.add_argument('--samples', type=int, default=4,
                    help='How many test samples to bake into ibex_inputs.h')
    ap.add_argument('--out_dir', default=None,
                    help='Output directory (default: inference_codes/crack_detection/original)')
    args = ap.parse_args()

    out_dir = args.out_dir or os.path.join(
        os.path.dirname(__file__), '..', '..',
        'inference_codes', 'crack_detection', 'original'
    )
    os.makedirs(out_dir, exist_ok=True)
    out_dir = os.path.abspath(out_dir)
    print(f"Exporting to: {out_dir}")

    torch.manual_seed(0)
    np.random.seed(0)

    # ---------- Load data + model ----------
    print("\nLoading dataset...")
    X, y = load_dataset()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE)
    X_train, X_val, y_train, y_val = train_test_split(
        X_train, y_train, test_size=0.125, stratify=y_train, random_state=RANDOM_STATE)

    cal_loader = DataLoader(WaveformDataset(X_val, y_val),
                            batch_size=BATCH_SIZE, shuffle=False)

    fp_net = CNN1D()
    pt_path = os.path.join(os.path.dirname(__file__), 'best_model.pt')
    fp_net.load_state_dict(torch.load(pt_path, map_location='cpu'))
    fp_net.eval()

    # ---------- Fold BN ----------
    print("Folding BatchNorm into Conv1d...")
    folded_net = fold_model(fp_net)

    # ---------- Build + calibrate quantized model ----------
    print(f"Building Quant_Model with all-{args.bits}bit weights...")
    bit_widths = [args.bits] * 6
    layer_mapping = mpq_quantize.create_layer_mapping(bit_widths)
    sign = mpq_quantize.calculate_minimum(cal_loader) >= 0
    quant_net = mpq_quantize.Quant_Model(folded_net, bit_widths, layer_mapping, sign)

    # Copy folded weights into quant_net (Quant_Model creates random weights)
    fp_state = folded_net.state_dict()
    prefixed = {'sequential.' + k: v for k, v in fp_state.items()}
    quant_net.load_state_dict(prefixed, strict=False)

    print("Calibrating PTQ...")
    from brevitas.graph.calibrate import calibration_mode
    quant_net.eval()
    with calibration_mode(quant_net):
        for x, _ in cal_loader:
            quant_net(x.float())

    # ---------- Extract integer params ----------
    print("Extracting integer params...")
    int_weights, int_biases, weight_scales, in_act_scales, out_act_scales = extract_quant_arrays(quant_net, cal_loader)
    print(f"  Quant layers: {len(int_weights)}")
    print(f"  in_act_scales (per layer): {[f'{s:.3e}' for s in in_act_scales]}")
    print(f"  weight_scales (per layer): {[f'{s:.3e}' for s in weight_scales]}")
    print(f"  out_act_scales (QuantIdentity/ReLU outputs): {len(out_act_scales)}")
    for name, s in out_act_scales:
        print(f"    {name}: {s:.3e}")

    assert len(int_weights) == 6, f"expected 6 quant layers, got {len(int_weights)}"

    # Per-layer multiplier:
    #   int_acc has scale s_acc = w_scale * in_act_scale
    #   output must be in the next layer's input activation scale
    #   For layers 0..4: out_scale = in_act_scales[i+1]
    #   For layer 5 (final): use o_quant's scale (last out_act_scale)
    mul_vals, shift_vals = [], []
    for i in range(6):
        if i + 1 < len(in_act_scales):
            out_scale = in_act_scales[i + 1]
        else:
            out_scale = out_act_scales[-1][1]   # o_quant output scale
        M = (weight_scales[i] * in_act_scales[i]) / out_scale
        q, s = quantize_multiplier(M)
        mul_vals.append(q)
        shift_vals.append(s + 7)
        print(f"  layer {i}: w_scale={weight_scales[i]:.3e}  in={in_act_scales[i]:.3e}  out={out_scale:.3e}  M={M:.6f}  q={q} shift={s+7}")

    # ---------- Reshape weights for C kernels ----------
    # Brevitas Conv1d.int_weight() shape: (C_out, C_in, K)
    # Reference conv1d.h expects:        F[C_out][K][C_in]
    # Linear's (C_out, C_in) is already what mlp_layer expects.
    conv_int_weights = []
    for i in range(4):
        w = int_weights[i]            # (C_out, C_in, K)
        w = np.transpose(w, (0, 2, 1)) # (C_out, K, C_in)
        conv_int_weights.append(w.astype(np.int32))
    fc_int_weights = [int_weights[4].astype(np.int32),
                      int_weights[5].astype(np.int32)]
    int_biases = [b.astype(np.int32) for b in int_biases]

    # ---------- Write cnn_weights.h ----------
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

    # ---------- Write ibex_cnn_params.h ----------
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

    # ---------- Write ibex_inputs.h ----------
    # Quantize the first `args.samples` test samples to int8 using input scale.
    print(f"Writing ibex_inputs.h ({args.samples} samples)...")
    input_scale = in_act_scales[0]
    # Pick a balanced mix: alternate cracked/intact
    cracked_idx = np.where(y_test == 0)[0][:args.samples // 2 + 1]
    intact_idx  = np.where(y_test == 1)[0][:args.samples // 2 + 1]
    pick = []
    for k in range(args.samples):
        pick.append(cracked_idx[k // 2] if k % 2 == 0 else intact_idx[k // 2])
    pick = np.array(pick)
    X_sel = X_test[pick]                      # (N, 4410)
    y_sel = y_test[pick]                      # (N,)
    quantized = np.round(X_sel / input_scale).astype(np.int32)
    quantized = np.clip(quantized, -128, 127)

    # Layout: input[L][C][N] — match lenet5 convention (sample is innermost)
    L = 4410
    C = 1
    N = args.samples
    with open(os.path.join(out_dir, 'ibex_inputs.h'), 'w') as f:
        f.write("#ifndef IBEX_INPUTS_H\n#define IBEX_INPUTS_H\n\n")
        f.write(f"#define NUM_SAMPLES {N}\n")
        f.write(f"#define IN_LEN {L}\n\n")
        f.write(f"// Labels (0=Cracked, 1=Intact): " +
                ", ".join(str(int(v)) for v in y_sel) + "\n")
        f.write(f"static const int input[{L}][{C}][{N}] = {{\n")
        for l in range(L):
            f.write("\t{")
            for c in range(C):
                f.write("{")
                for n in range(N):
                    f.write(str(int(quantized[n, l])))
                    if n != N - 1:
                        f.write(", ")
                f.write("}")
            f.write("}")
            if l != L - 1:
                f.write(",")
            f.write("\n")
        f.write("};\n\n")
        f.write("static const int labels[" + str(N) + "] = {")
        f.write(", ".join(str(int(v)) for v in y_sel))
        f.write("};\n")
        f.write("\n#endif /* IBEX_INPUTS_H */\n")

    print("\nDone.")
    print(f"  Wrote: {out_dir}/cnn_weights.h")
    print(f"  Wrote: {out_dir}/ibex_cnn_params.h")
    print(f"  Wrote: {out_dir}/ibex_inputs.h")


if __name__ == '__main__':
    main()
