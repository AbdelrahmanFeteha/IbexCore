"""
Export quantized CNN1D model to PACKED C headers for Ibex optimized inference.
Targets the custom MAC kernels in conv1d_opt.h / fully_connected_opt.h.

Usage:
    python export_c_opt.py [--bits b0,b1,b2,b3,b4,b5] [--samples N] [--out_dir PATH]

    --bits  comma-separated per-layer bit widths for the 6 quantizable layers
            (b0=conv1 b1=conv2 b2=conv3 b3=conv4 b4=FC1 b5=FC2), default 4,4,4,4,2,2
    --samples   test samples to bake into ibex_inputs.h (default 4)
    --out_dir   output directory (default inference_codes/crack_detection/optimized)

Outputs (to out_dir):
    cnn_weights.h     — packed filter/weight/bias arrays
    ibex_cnn_params.h — BITS_* macros, MV/SV scalars, SB arrays
    ibex_inputs.h     — packed (pre-shifted) input samples

Weight packing conventions (verified against configure_ibex.py):
    Conv weights W[C_out, C_in, K] → transposed to [C_out, K, C_in], then:
        8-bit: fil[C_out//4][K][C_in]      combine_values(W[4i:4i+4, k, c])         vec(4)
        4-bit: fil[C_out//4][K][C_in//2]   combine_values(W[4i:4i+4, k, 2j:2j+2])  (4,2)
        2-bit: fil[C_out//4][K][C_in//4]   combine_values(W[4i:4i+4, k, 4j:4j+4])  (4,4)
    For 1ch (C_in=1): pad C_in to 4 with zeros, then same formula → fil_dim[2]=1.
    FC weights W[C_out, C_in]: same slicing on 2D.
    Biases: cast to int8, combine_values(bias[4i:4i+4]) → B[C_out//4].
    MV  = (q<<24)|(q<<16)|(q<<8)|q
    SV  = (sh<<27)|(sh<<20)|(sh<<13)|(sh<<6)|1   (relu_bit=1 for all layers)
    SB  = mode   (zero bias-shifts for PTQ; mode encodes bit-width + signed flag)
"""

import os
import sys
import copy
import ctypes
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
from export_c import fold_model, quantize_multiplier, extract_quant_arrays


# ============================================================
# Weight / value packing
# ============================================================

def combine_values(vec):
    """Pack values MSB-first into 32-bit int (copied from configure_ibex.py)."""
    combined = 0
    dims = np.shape(vec)
    if dims == (2, 2):
        vec = [vec[0][0], vec[1][0], vec[0][1], vec[1][1]]
    elif dims == (2, 4):
        vec = [vec[0][0], vec[1][0], vec[0][1], vec[1][1],
               vec[0][2], vec[1][2], vec[0][3], vec[1][3]]
    elif dims == (4, 2):
        vec = [vec[0][0], vec[1][0], vec[2][0], vec[3][0],
               vec[0][1], vec[1][1], vec[2][1], vec[3][1]]
    elif dims == (4, 4):
        vec = [vec[0][0], vec[1][0], vec[2][0], vec[3][0],
               vec[0][1], vec[1][1], vec[2][1], vec[3][1],
               vec[0][2], vec[1][2], vec[2][2], vec[3][2],
               vec[0][3], vec[1][3], vec[2][3], vec[3][3]]
    n = len(vec)
    if n not in [1, 2, 4, 8, 16]:
        raise ValueError(f"combine_values: unsupported length {n}")
    div_s = 32 // n
    keep = (1 << div_s) - 1
    for v in vec:
        combined = (combined << div_s) | (int(v) & keep)
    return combined


def _to_c_int(val):
    """Convert possibly-large unsigned Python int to signed C int32 representation."""
    return ctypes.c_int(val).value


def pack_conv_weights(W_int, bit_width):
    """
    Pack conv weights for the optimized kernel.

    W_int : numpy array shape [C_out, C_in, K] (PyTorch format)
    Returns packed numpy int32 array of shape:
        8-bit → [C_out//4][K][C_in]
        4-bit → [C_out//4][K][C_in//2]
        2-bit → [C_out//4][K][C_in//4]
    """
    C_out, C_in, K = W_int.shape

    # Pad C_out to multiple of 4
    r = C_out % 4
    if r:
        W_int = np.concatenate([W_int, np.zeros((4 - r, C_in, K), dtype=W_int.dtype)], axis=0)
        C_out = W_int.shape[0]

    # Pad C_in to multiple of 4 (needed for 2-bit; harmless for higher bit-widths)
    r = C_in % 4
    if r:
        W_int = np.concatenate([W_int, np.zeros((C_out, 4 - r, K), dtype=W_int.dtype)], axis=1)
        C_in = W_int.shape[1]

    # Transpose to [C_out, K, C_in]
    W = np.transpose(W_int, (0, 2, 1))
    cout_g = C_out // 4

    if bit_width == 8:
        packed = np.zeros((cout_g, K, C_in), dtype=np.int64)
        for i in range(cout_g):
            for k in range(K):
                for c in range(C_in):
                    packed[i, k, c] = combine_values(W[4*i:4*i+4, k, c])
    elif bit_width == 4:
        cin_p = C_in // 2
        packed = np.zeros((cout_g, K, cin_p), dtype=np.int64)
        for i in range(cout_g):
            for k in range(K):
                for j in range(cin_p):
                    packed[i, k, j] = combine_values(W[4*i:4*i+4, k, 2*j:2*j+2])
    elif bit_width == 2:
        cin_p = C_in // 4
        packed = np.zeros((cout_g, K, cin_p), dtype=np.int64)
        for i in range(cout_g):
            for k in range(K):
                for j in range(cin_p):
                    packed[i, k, j] = combine_values(W[4*i:4*i+4, k, 4*j:4*j+4])
    else:
        raise ValueError(f"bit_width must be 2, 4, or 8; got {bit_width}")

    return np.array([[[ _to_c_int(v) for v in row] for row in plane] for plane in packed],
                    dtype=np.int32)


def pack_fc_weights(W_int, bit_width):
    """
    Pack FC weights for mlp_layer_Nbits.

    W_int : numpy array shape [C_out, C_in]
    Returns (packed_array, num_outputs, num_inputs) where:
        packed shape  8-bit → [C_out//4][C_in]
                      4-bit → [C_out//4][C_in//2]
                      2-bit → [C_out//4][C_in//4]
        num_outputs = C_out // 4
        num_inputs  = C_in  // 4
    """
    C_out, C_in = W_int.shape

    # Pad both dims to multiples of 4
    r = C_out % 4
    if r:
        W_int = np.concatenate([W_int, np.zeros((4 - r, C_in), dtype=W_int.dtype)], axis=0)
        C_out = W_int.shape[0]
    r = C_in % 4
    if r:
        W_int = np.concatenate([W_int, np.zeros((C_out, 4 - r), dtype=W_int.dtype)], axis=1)
        C_in = W_int.shape[1]

    cout_g = C_out // 4
    cin_g  = C_in  // 4

    if bit_width == 8:
        packed = np.zeros((cout_g, C_in), dtype=np.int64)
        for i in range(cout_g):
            for c in range(C_in):
                packed[i, c] = combine_values(W_int[4*i:4*i+4, c])
    elif bit_width == 4:
        cin_p = C_in // 2
        packed = np.zeros((cout_g, cin_p), dtype=np.int64)
        for i in range(cout_g):
            for j in range(cin_p):
                packed[i, j] = combine_values(W_int[4*i:4*i+4, 2*j:2*j+2])
    elif bit_width == 2:
        cin_p = C_in // 4
        packed = np.zeros((cout_g, cin_p), dtype=np.int64)
        for i in range(cout_g):
            for j in range(cin_p):
                packed[i, j] = combine_values(W_int[4*i:4*i+4, 4*j:4*j+4])
    else:
        raise ValueError(f"bit_width must be 2, 4, or 8")

    arr = np.array([[_to_c_int(v) for v in row] for row in packed], dtype=np.int32)
    return arr, cout_g, cin_g


def pack_bias(bias_np, C_out):
    """
    Pack biases as int8 (4 per 32-bit word) for optimized kernels, with a
    per-channel right-shift so large biases survive the int8 storage.

    The hardware (neural_unit.sv lines 144-151) loads each bias byte
    sign-extended AND left-shifted by the matching field in the SB word, i.e.
    accumulator_init = (int8)stored_bias << shift. So we store
    stored_bias = round(int_bias >> shift) with shift chosen so |stored| fits
    int8, and emit `shift` via make_sb. Without this, biases beyond ±127
    (true for conv2/3/4 here, up to ±3432) get clipped and corrupt the output.

    Returns (packed_words [C_out_padded//4], shifts [C_out_padded]).
    """
    # Pad to multiple of 4
    r = C_out % 4
    C_out_p = C_out + (4 - r if r else 0)
    padded = np.zeros(C_out_p, dtype=np.int64)
    padded[:len(bias_np)] = bias_np

    # Per-channel shift so |bias >> shift| fits int8 (~7 bits + sign).
    shifts = np.floor(np.log2(np.abs(padded) + 1e-10)).astype(np.int64) - 6
    shifts = np.clip(shifts, 0, 31)             # SB field is 5 bits
    r_bias = padded >> shifts                   # arithmetic shift (signed)
    b8 = r_bias.astype(np.int8)                 # now guaranteed in range

    cout_g = C_out_p // 4
    packed = np.zeros(cout_g, dtype=np.int64)
    for i in range(cout_g):
        packed[i] = combine_values(b8[4*i:4*i+4].tolist())

    return (np.array([_to_c_int(v) for v in packed], dtype=np.int32),
            shifts.astype(np.int64))


def make_sb(bit_width, C_out, shifts, signed_input=False):
    """
    Build SB (bias_shift_mode) array of shape [C_out_padded // 4].

    Each word packs the per-lane bias shift in bits[31:6] plus the mode in
    bits[2:0], matching neural_unit.sv:
        SB[i] = (sh[4i+0] << 27) | (sh[4i+1] << 20)
              | (sh[4i+2] << 13) | (sh[4i+3] <<  6) | mode
    The lane order matches the bias byte order (combine_values is MSByte-first,
    and HW loads byte[31:24]→lane0 << SB[31:27], etc.).
    mode: 8b→0, 4b→2, 2b→3; +4 if signed_input.
    """
    base = {8: 0, 4: 2, 2: 3}[bit_width]
    mode = base + (4 if signed_input else 0)

    r = C_out % 4
    C_out_p = C_out + (4 - r if r else 0)
    cout_g = C_out_p // 4

    sb = np.zeros(cout_g, dtype=np.int64)
    for i in range(cout_g):
        s0, s1, s2, s3 = (int(shifts[4*i + t]) for t in range(4))
        sb[i] = (s0 << 27) | (s1 << 20) | (s2 << 13) | (s3 << 6) | mode
    return np.array([_to_c_int(v) for v in sb], dtype=np.int32)


def make_mv(q):
    """Replicate 8-bit multiplier q into all 4 byte lanes: (q<<24)|(q<<16)|(q<<8)|q."""
    q = int(q) & 0xFF
    val = (q << 24) | (q << 16) | (q << 8) | q
    return _to_c_int(val)


def make_sv(sh, relu=True):
    """
    Pack output shift into 4 lanes with relu bit:
    (sh<<27)|(sh<<20)|(sh<<13)|(sh<<6)|relu_bit
    sh is s+7 from quantize_multiplier().
    """
    sh = int(sh) & 0x1F
    relu_bit = 1 if relu else 0
    val = (sh << 27) | (sh << 20) | (sh << 13) | (sh << 6) | relu_bit
    return _to_c_int(val)


# ============================================================
# C array emitters
# ============================================================

def emit_3d(name, arr):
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


def emit_2d(name, arr):
    d0, d1 = arr.shape
    lines = [f"static const int {name}[{d0}][{d1}] = {{"]
    for i in range(d0):
        row = ", ".join(str(int(arr[i, j])) for j in range(d1))
        lines.append(f"\t{{{row}}}" + ("," if i < d0 - 1 else ""))
    lines.append("};")
    return "\n".join(lines)


def emit_1d(name, arr):
    n = len(arr)
    row = ", ".join(str(int(arr[i])) for i in range(n))
    return f"static const int {name}[{n}] = {{\n\t{row}\n}};"


# ============================================================
# Main
# ============================================================

def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--bits', default='4,4,4,4,2,2',
                    help='Per-layer bit widths: b0,b1,b2,b3,b4,b5 (conv1–4 + FC1–2)')
    ap.add_argument('--samples', type=int, default=4)
    ap.add_argument('--out_dir', default=None)
    args = ap.parse_args()

    bit_widths = [int(x) for x in args.bits.split(',')]
    assert len(bit_widths) == 6, "Need exactly 6 bit widths"
    assert all(b in (2, 4, 8) for b in bit_widths), "Each bit width must be 2, 4, or 8"

    out_dir = args.out_dir or os.path.join(
        os.path.dirname(__file__), '..', '..',
        'inference_codes', 'crack_detection', 'optimized'
    )
    os.makedirs(out_dir, exist_ok=True)
    out_dir = os.path.abspath(out_dir)
    print(f"Exporting to: {out_dir}  bits={bit_widths}")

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

    # ---------- Fold BN + build quantized model ----------
    print("Folding BatchNorm...")
    folded_net = fold_model(fp_net)

    print(f"Building Quant_Model with per-layer bits {bit_widths}...")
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

    # ---------- Extract integer params ----------
    print("Extracting integer params...")
    int_weights, int_biases, weight_scales, in_act_scales, out_act_scales = \
        extract_quant_arrays(quant_net, cal_loader)
    assert len(int_weights) == 6

    # Per-layer requantization multiplier/shift
    mul_vals, shift_vals = [], []
    for i in range(6):
        if i + 1 < len(in_act_scales):
            out_scale = in_act_scales[i + 1]
        else:
            out_scale = out_act_scales[-1][1]
        M = (weight_scales[i] * in_act_scales[i]) / out_scale
        q, s = quantize_multiplier(M)
        mul_vals.append(q)
        shift_vals.append(s + 7)
        print(f"  layer {i} ({bit_widths[i]}b): q={q}  sh={s+7}  M={M:.6f}")

    # ---------- Pack weights ----------
    print("\nPacking weights...")

    # Conv1 weights: [32, 1, 64] → 1ch, pad C_in to 4
    W0_raw = int_weights[0]   # [C_out=32, C_in=1, K=64]
    C_in_padded = max(4, W0_raw.shape[1])
    if W0_raw.shape[1] < 4:
        pad = np.zeros((W0_raw.shape[0], 4 - W0_raw.shape[1], W0_raw.shape[2]), dtype=W0_raw.dtype)
        W0_raw = np.concatenate([W0_raw, pad], axis=1)
    F1_packed = pack_conv_weights(W0_raw, bit_widths[0])

    F2_packed = pack_conv_weights(int_weights[1], bit_widths[1])
    F3_packed = pack_conv_weights(int_weights[2], bit_widths[2])
    F4_packed = pack_conv_weights(int_weights[3], bit_widths[3])

    W1_packed, W1_nout, W1_nin = pack_fc_weights(int_weights[4], bit_widths[4])
    W2_packed, W2_nout, W2_nin = pack_fc_weights(int_weights[5], bit_widths[5])

    print(f"  F1 shape: {F1_packed.shape}  F2: {F2_packed.shape}  "
          f"F3: {F3_packed.shape}  F4: {F4_packed.shape}")
    print(f"  W1 shape: {W1_packed.shape}  W2: {W2_packed.shape}")

    # Pack biases (int8 + per-channel shift so large biases survive)
    B_packed, bias_shifts = [], []
    for i in range(6):
        bw, sh = pack_bias(int_biases[i], int_weights[i].shape[0])
        B_packed.append(bw)
        bias_shifts.append(sh)
    print(f"  Bias shapes: {[b.shape for b in B_packed]}")
    print(f"  Bias shift max per layer: {[int(s.max()) for s in bias_shifts]}")

    # ---------- Build SB / MV / SV ----------
    # Layer 0: signed audio input → mode+4. SB also carries the bias shifts.
    SB = [make_sb(bit_widths[i], int_weights[i].shape[0], bias_shifts[i],
                  signed_input=(i == 0))
          for i in range(6)]

    MV = [make_mv(mul_vals[i]) for i in range(6)]
    # ReLU on every layer except the final classifier (layer 5): its logits are
    # signed and ReLU would clip negatives to 0, destroying the argmax.
    SV = [make_sv(shift_vals[i], relu=(i != 5)) for i in range(6)]

    print(f"  MV: {[hex(v & 0xFFFFFFFF) for v in MV]}")
    print(f"  SV: {[hex(v & 0xFFFFFFFF) for v in SV]}")

    # ---------- Write cnn_weights.h ----------
    print("\nWriting cnn_weights.h...")
    with open(os.path.join(out_dir, 'cnn_weights.h'), 'w') as f:
        f.write("#ifndef CNN_WEIGHTS_H\n#define CNN_WEIGHTS_H\n\n")
        f.write(emit_3d("F1", F1_packed) + "\n\n")
        f.write(emit_3d("F2", F2_packed) + "\n\n")
        f.write(emit_3d("F3", F3_packed) + "\n\n")
        f.write(emit_3d("F4", F4_packed) + "\n\n")
        f.write(emit_2d("W1", W1_packed) + "\n\n")
        f.write(emit_2d("W2", W2_packed) + "\n\n")
        for i, b in enumerate(B_packed):
            f.write(emit_1d(f"B{i+1}", b) + "\n\n")
        f.write("#endif /* CNN_WEIGHTS_H */\n")

    # ---------- Write ibex_cnn_params.h ----------
    print("Writing ibex_cnn_params.h...")
    with open(os.path.join(out_dir, 'ibex_cnn_params.h'), 'w') as f:
        f.write("#ifndef IBEX_CNN_PARAMS_H\n#define IBEX_CNN_PARAMS_H\n\n")
        names = ['CONV1', 'CONV2', 'CONV3', 'CONV4', 'FC1', 'FC2']
        for i, name in enumerate(names):
            f.write(f"#define BITS_{name} {bit_widths[i]}\n")
        f.write("\n")
        for i in range(6):
            f.write(f"#define MV{i+1} {MV[i]}\n")
        f.write("\n")
        for i in range(6):
            f.write(f"#define SV{i+1} {SV[i]}\n")
        f.write("\n")
        for i, sb in enumerate(SB):
            f.write(emit_1d(f"SB{i+1}", sb) + "\n\n")
        f.write("#endif /* IBEX_CNN_PARAMS_H */\n")

    # ---------- Write ibex_inputs.h ----------
    print(f"Writing ibex_inputs.h ({args.samples} samples)...")
    input_scale = in_act_scales[0]
    cracked_idx = np.where(y_test == 0)[0]
    intact_idx  = np.where(y_test == 1)[0]
    pick = []
    for k in range(args.samples):
        pick.append(cracked_idx[k // 2] if k % 2 == 0 else intact_idx[k // 2])
    pick = np.array(pick)
    X_sel = X_test[pick]
    y_sel = y_test[pick]
    # Quantize and pre-shift: activation in MSByte per 1ch packing convention
    q_int8 = np.clip(np.round(X_sel / input_scale), -128, 127).astype(np.int32)
    shifted = ((q_int8 & 0xFF) << 24).astype(np.int32)
    # Apply signed int32 interpretation for C
    shifted = np.array([[ctypes.c_int(int(v)).value for v in row] for row in shifted],
                       dtype=np.int32)

    L, C, N = 4410, 1, args.samples
    with open(os.path.join(out_dir, 'ibex_inputs.h'), 'w') as f:
        f.write("#ifndef IBEX_INPUTS_H\n#define IBEX_INPUTS_H\n\n")
        f.write(f"#define NUM_SAMPLES {N}\n")
        f.write(f"#define IN_LEN {L}\n\n")
        f.write(f"// Labels (0=Cracked, 1=Intact): " +
                ", ".join(str(int(v)) for v in y_sel) + "\n")
        f.write(f"// Input pre-shifted: each element = (quantized_int8 & 0xFF) << 24\n")
        f.write(f"static const int input[{L}][{C}][{N}] = {{\n")
        for l in range(L):
            f.write("\t{{")
            for n in range(N):
                f.write(str(int(shifted[n, l])))
                if n < N - 1:
                    f.write(", ")
            f.write("}}")
            if l < L - 1:
                f.write(",")
            f.write("\n")
        f.write("};\n\n")
        f.write(f"static const int labels[{N}] = {{")
        f.write(", ".join(str(int(v)) for v in y_sel))
        f.write("};\n\n")
        f.write("#endif /* IBEX_INPUTS_H */\n")

    print("\nDone.")
    print(f"  FC1 groups: num_inputs={W1_nin}  num_outputs={W1_nout}")
    print(f"  FC2 groups: num_inputs={W2_nin}  num_outputs={W2_nout}")
    print(f"  Wrote: {out_dir}/cnn_weights.h")
    print(f"  Wrote: {out_dir}/ibex_cnn_params.h")
    print(f"  Wrote: {out_dir}/ibex_inputs.h")


if __name__ == '__main__':
    main()
