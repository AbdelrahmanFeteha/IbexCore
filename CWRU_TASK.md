# CWRU Bearing Fault Detection — Parallel Task Brief

## What This Is

This repo implements a mixed-precision inference framework for the Ibex RISC-V core, targeting a
**WF-IoT 2026 paper** (deadline end of May 2026). The hardware, toolchain, and primary workload
(acoustic concrete crack detection) are complete with full results. Your task is to add a **second
IoT signal processing workload** — CWRU bearing fault detection — to strengthen the paper's claim
that the framework generalizes across IoT signal processing tasks.

Read `CLAUDE.md` for full infrastructure, pipeline, and results details. This document covers only
the CWRU-specific work.

---

## Your Task (end-to-end)

1. Download + preprocess CWRU dataset → fixed-length segments with binary labels
2. Train FP32 1D CNN
3. Run PTQ uniform baselines + sensitivity probe + full DSE sweep (729 configs)
4. Export quantized C headers (reference + optimized variants)
5. Build and simulate on Ibex (Verilator) for key configs
6. Record cycle counts + accuracy/F1

The goal is a results table parallel to the crack detection results in `CLAUDE.md §CENTRALIZED
RESULTS`. The paper question is: **does CWRU show the same precision-sensitivity pattern as crack
detection?** (2-bit collapse? FC precision free? Same sweet spot?)

---

## Dataset

**Source:** `https://engineering.case.edu/bearingdatacenter/download-data`

Files are `.mat` format. Download the **12kHz drive-end data, 0 HP load only**:

| Files | Label |
|---|---|
| `Normal_*.mat` (4 files) | 0 = Intact |
| `IR007_0.mat`, `IR014_0.mat`, `IR021_0.mat` | 1 = Fault |
| `OR007@6_0.mat`, `OR014@6_0.mat`, `OR021@6_0.mat` | 1 = Fault |
| `B007_0.mat`, `B014_0.mat`, `B021_0.mat` | 1 = Fault |

~15 files, ~50MB total. Put them in `Specimens/CWRU/` (parallel to the crack detection data in
`Specimens/`).

**Preprocessing:**

```python
import scipy.io, numpy as np

def load_cwru_mat(path, label):
    mat = scipy.io.loadmat(path)
    # Key name varies: look for the key ending in '_DE_time'
    key = [k for k in mat.keys() if k.endswith('DE_time')][0]
    signal = mat[key].squeeze().astype(np.float32)
    # Normalize to [-1, 1]
    signal = signal / np.max(np.abs(signal))
    # Segment into non-overlapping windows
    WINDOW = 4096
    segments = [signal[i:i+WINDOW] for i in range(0, len(signal) - WINDOW, WINDOW)]
    return [(seg, label) for seg in segments]
```

Window size **4096** samples (≈0.34s at 12kHz, divisible by the model's total stride 4×2×2×2=32,
standard in CWRU literature).

Split 80/10/10 train/val/test, stratified by label, `random_state=42`. Report per-class F1 (not
just accuracy) — the dataset is imbalanced.

---

## Model

Reuse `mpq/our_model/model.py`'s `CNN1D` class with `input_length=4096` instead of 4410.
Architecture is otherwise identical: 4 conv blocks (1→32→64→128→256 channels, stride-based
downsampling) + GAP + 2 FC (256→64→2). Binary output.

Save trained weights to `mpq/cwru/best_model.pt`.

---

## Quantization + DSE

Create `mpq/cwru/quantize.py` by copying `mpq/our_model/quantize.py` and changing:
- Dataset loading (CWRU segments instead of WAV files)
- `best_model.pt` path → `mpq/cwru/best_model.pt`
- Input shape: `(B, 1, 4096)`

Run all three modes:
```bash
source .venv/bin/activate
python mpq/cwru/quantize.py --mode uniform   # all-8, all-4, all-2 baselines
python mpq/cwru/quantize.py --mode probe     # [2,2,2,2,8,8] vs [8,8,8,8,2,2]
python mpq/cwru/quantize.py --mode dse       # full 729-config sweep
```

Results: `mpq/cwru/dse_{configs,accs,f1s,cycles}.npy` and `mpq/cwru/dse_sweep.log`.

---

## C Export

### Reference (Phase 1 — pipeline validation)

Create `mpq/cwru/export_c.py` based on `mpq/our_model/export_c.py` (same logic, different
model/paths). Outputs go to `inference_codes/cwru_bearing/original/`.

Create `inference_codes/cwru_bearing/original/cwru_bearing.c` based on
`inference_codes/crack_detection/original/crack_detection.c` — the layer call sequence is
identical (4 conv + GAP + 2 FC). Change model name, input array name, and output file paths.

```bash
python mpq/cwru/export_c.py --bits 8 --samples 4
make -C inference_codes/cwru_bearing/original
```

### Optimized (Phase 2 — real cycle counts)

Create `mpq/cwru/export_c_opt.py` based on `mpq/our_model/export_c_opt.py`.
Create `inference_codes/cwru_bearing/optimized/cwru_bearing.c` based on
`inference_codes/crack_detection/optimized/crack_detection.c`.

```bash
python mpq/cwru/export_c_opt.py --bits 4,4,4,4,2,2 --samples 4
make -C inference_codes/cwru_bearing/optimized
```

---

## Running the Simulator

```bash
# Full path to the Verilator binary (already built, do not rebuild unless asked)
SIM=./extended_ibex/ibex_simple_system/build/lowrisc_ibex_ibex_simple_system_0/sim-verilator/Vibex_simple_system

# Reference run (plain C kernels)
$SIM --load-elf inference_codes/cwru_bearing/original/cwru_bearing.elf +ibex_tracer_enable=0

# Optimized run
$SIM --load-elf inference_codes/cwru_bearing/optimized/cwru_bearing.elf +ibex_tracer_enable=0
```

Stage ELFs to `sim_runs/elfs/cwru_<config>.elf` and outputs to `sim_runs/out_cwru_<config>.txt`
(parallel to existing crack detection files).

**Priority configs to simulate (in order):**
1. Reference plain-C (baseline for speedup denominator)
2. `[8,8,8,8,8,8]`
3. `[4,4,4,4,2,2]` (expected sweet spot)
4. `[2,2,2,2,2,2]` (expected collapse — confirm pattern)
5. Top Pareto configs from DSE sweep

---

## Results Table to Fill

| Config | Accuracy | F1 (Fault) | Cycles (Verilator) | Speedup vs ref |
|---|---|---|---|---|
| FP32 | | | — | — |
| reference plain-C | — | — | | 1× |
| `[8,8,8,8,8,8]` | | | | |
| `[4,4,4,4,4,4]` | | | | |
| `[4,4,4,4,2,2]` | | | | |
| `[2,2,2,2,2,2]` | | | | |
| top Pareto config | | | | |

---

## Critical Simulator Flags (do not skip)

- **ALWAYS** `--load-elf <path>` — never `--meminit=ram,<path>` (word-offset bug with 16MB RAM)
- **ALWAYS** `+ibex_tracer_enable=0` — without it the tracer writes tens of GB to disk
- Reference kernel sims are slow (~30+ min per inference). Use `--samples 1` for Phase 1
  validation; use `--samples 4` for final Phase 2 numbers.
- Last printed line may be cut when redirecting to file — use `2>&1 | tee out.txt` instead of `> out.txt`

---

## Environment Setup

The toolchain and Verilator are already installed. Just activate the venv:

```bash
cd ~/ibex_mixed_precision
source .venv/bin/activate
```

If torch/brevitas are missing (can happen after a fresh WSL session):
```bash
.venv/bin/pip install --use-pep517 torch==2.3.1 torchvision==0.18.1 scikit-learn==1.5.0 \
    matplotlib==3.9.0 torchinfo librosa git+https://github.com/Xilinx/brevitas
```

Keep all files in `~/ibex_mixed_precision/` (Linux filesystem), not under `/mnt/c/`.

---

## Files to Create (checklist)

```
Specimens/CWRU/                          ← raw .mat files go here
mpq/cwru/
    quantize.py                          ← copy + adapt from mpq/our_model/quantize.py
    export_c.py                          ← copy + adapt from mpq/our_model/export_c.py
    export_c_opt.py                      ← copy + adapt from mpq/our_model/export_c_opt.py
    best_model.pt                        ← trained FP32 weights
    dse_{configs,accs,f1s,cycles}.npy   ← DSE sweep outputs
    dse_sweep.log
inference_codes/cwru_bearing/
    original/
        cwru_bearing.c                   ← copy + adapt from crack_detection/original/
        Makefile                         ← copy from crack_detection/original/
        cnn_weights.h                    ← generated by export_c.py
        ibex_cnn_params.h                ← generated by export_c.py
        ibex_inputs.h                    ← generated by export_c.py
    optimized/
        cwru_bearing.c                   ← copy + adapt from crack_detection/optimized/
        Makefile                         ← copy from crack_detection/optimized/
        cnn_weights.h                    ← generated by export_c_opt.py
        ibex_cnn_params.h                ← generated by export_c_opt.py
        ibex_inputs.h                    ← generated by export_c_opt.py
sim_runs/
    elfs/cwru_<config>.elf              ← staged ELFs
    out_cwru_<config>.txt               ← raw sim output
```

Everything else (C kernels, linker script, simulator binary) is already in the repo — do not
modify it.
