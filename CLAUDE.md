# CLAUDE.md — ibex_mixed_precision

## What We Are Doing

We are extending the work of Armeniakos et al. (ICCAD '24) to produce a paper targeting **WF-IoT 2026** (IEEE World Forum on IoT, Abu Dhabi, deadline end of May 2026).

The original paper introduced a mixed-precision inference framework for the Ibex RISC-V core, extending its ISA with three custom MAC instructions (2/4/8-bit weight precision, always 8-bit activations) and validating it on image classification models (LeNet, CIFAR-10 CNN, MCUNet, MobileNetV1).

**Our contribution** is applying this framework to **IoT signal processing workloads** — an architecture class the original paper never evaluated. The core argument is that real IoT nodes are predominantly sensor devices running signal processing workloads, and this framework has only been characterized on image classification. We demonstrate what the mixed-precision accuracy/efficiency tradeoff looks like for signal inference on embedded hardware.

Our **primary starting point** is 1D CNN inference, using structural defect detection (acoustic/vibration-based concrete crack detection) as the initial application. We may expand to additional model architectures or workloads as the work develops.

This is an application study. The Ibex hardware and custom instructions are unchanged. Our work is: adapting the C inference kernels for 1D convolution (first), quantizing our model(s) with Brevitas, running the DSE and Verilator simulation, and reporting the results. Additional architectures may follow if time and results warrant it.

---

## The Framework (from upstream repo)

The repo contains four main components:

1. **Extended Ibex core** — modified Ibex in SystemVerilog with the custom ALU unit and three new instructions. Build targets for both a simple standalone system and an FPGA demo system. We use the simple system for simulation.
2. **RISC-V GNU toolchain** — must be patched to recognize the custom instructions before building. Patch targets are `riscv-opc.h` and `riscv-opc.c` in binutils. Built for RV32IMC.
3. **Inference codes** — C programs implementing NN inference using the custom `nn_mac_8b`, `nn_mac_4b`, `nn_mac_2b` instructions via inline assembly intrinsics. Existing examples cover LeNet, MobileNetV1 etc. **1D conv kernels do not exist yet and are the first thing to be written; additional kernel types may follow.**
4. **Mixed-precision quantization (mpq)** — Python scripts using Brevitas for PTQ/QAT and design space exploration across precision configurations. Outputs quantized weights and auto-generated C code for a given model.

---

## Custom Instructions (reference)

| Instruction   | Weight precision   | MACs/cycle | Notes                    |
| ------------- | ------------------ | ---------- | ------------------------ |
| `nn_mac_8b` | 8-bit × 4 packed  | 4          | Mode 1: parallelism only |
| `nn_mac_4b` | 4-bit × 8 packed  | 8          | Mode 2: + multi-pumping  |
| `nn_mac_2b` | 2-bit × 16 packed | 16         | Mode 3: + soft SIMD      |

Activations are always 8-bit. Accumulator is 32-bit. Output is requantized to 8-bit after each layer.

---

## Setup Sequence

### 1. RISC-V Toolchain

Install dependencies, clone `riscv-gnu-toolchain`, patch the two binutils files with the custom instruction encodings (see README), then build for RV32IMC:

```bash
./configure --prefix=/opt/riscv --with-arch=rv32imc --with-abi=ilp32 --with-isa-spec=2.2
sudo make && make install
```

Add `/opt/riscv/bin` to PATH. Verify with `riscv32-unknown-elf-gcc --version`.

### 2. Verilator v5.008

Must be exactly this version. Clone from git, checkout `v5.008`, build from source. Verify with `verilator --version`.

### 3. Python environment + FuseSoC

```bash
python3 -m venv .venv
source .venv/bin/activate
pip3 install -U -r python-requirements.txt
```

### 4. Build Ibex Simple System simulation

```bash
cd extended_ibex/ibex_simple_system/
fusesoc --cores-root=. run --target=sim --setup --build \
  lowrisc:ibex:ibex_simple_system --RV32E=0 --RV32M=ibex_pkg::RV32MSingleCycle
```

### 5. Verify pipeline with existing example

```bash
make -C inference_codes/lenet5_mnist/optimized
./extended_ibex/ibex_simple_system/build/.../Vibex_simple_system \
  --meminit=ram,./inference_codes/lenet5_mnist/optimized/lenet5_mnist.elf
```

A successful run prints cycle count and performance counters. This confirms the full toolchain → simulation pipeline is working before we touch anything new.

---

## Repo Structure (detailed)

### `assets/figures/`

Paper figures only — Ibex microarchitecture diagram, workflow diagram, Pareto frontier plot. Reference only.

---

### `extended_ibex/` — The Hardware

Two sub-targets:

**`ibex_simple_system/`** — used for all simulation. Ibex core + minimal peripherals (UART, memory). Built with Verilator. The modified/added RTL files under `rtl/` are:

| File                                                                           | What it does                                                            |
| ------------------------------------------------------------------------------ | ----------------------------------------------------------------------- |
| `ibex_alu.sv`                                                                | Standard ALU, wired to delegate to the neural unit                      |
| `ibex_decoder.sv`                                                            | Instruction decoder, extended to recognize the 3 custom opcodes         |
| `neur_decoder.sv`                                                            | **New** — decodes `nn_mac_8b/4b/2b` and `neur_init/neur_res` |
| `neural_unit.sv`                                                             | **New** — top-level custom execution unit, orchestrates the MAC  |
| `neur_control_unit.sv`                                                       | **New** — FSM controlling multi-cycle MAC execution              |
| `neur_out_unit.sv`                                                           | **New** — requantization: multiply + right-shift back to 8-bit   |
| `mul_add_block.sv`, `mult_block.sv`, `mult_16_bits.sv`, `add_block.sv` | **New** — packed 2/4/8-bit multipliers and adder tree            |

**`ibex_demo_system/`** — FPGA target (Arty A7). Not used for our work.

---

### `inference_codes/` — The C Software

**`common/`** — shared kernel library used by all models:

| File                                              | What it does                                                                                                                            |
| ------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------- |
| `conv2d.h`                                      | Reference 2D conv — plain C, no custom instructions                                                                                    |
| `conv2d_opt.h`                                  | Optimized 2D conv — inner MAC replaced with `asm volatile("nn_mac_8b/4b/2b ...")`, has variants per bit-width                        |
| `conv1d.h`                                      | **Our new** reference 1D conv kernel + `maxpool1` / `avgpool1` / `global_avgpool1` / `flatten1`                           |
| `conv1d_opt.h`                                  | **Our new** optimized 1D conv — 8/4/2-bit variants with custom MAC instructions, plus `_1ch` variants for the first conv layer |
| `dws_conv.h` / `dws_conv_opt.h`               | Same but for depthwise-separable conv (MobileNet)                                                                                       |
| `fully_connected.h` / `fully_connected_opt.h` | Dense layer, reference and optimized                                                                                                    |
| `simple_system_common.h/.c`                     | UART print, cycle counter read — bare-metal OS shim                                                                                    |
| `crt0.S`                                        | Startup assembly — sets up stack, calls `main`                                                                                       |
| `link.ld`                                       | Linker script — places code/data in Ibex's memory map                                                                                  |
| `common.mk`                                     | Shared Makefile variables (toolchain path, compile flags)                                                                               |

**Per-model directories** (`lenet5_mnist/`, `cifar10_dws_cnn/`, `mcunet_vww/`, `elderly_fall/`, `uci_fann_net/`, **`crack_detection/`** — ours) each have:

- `original/` — reference kernels, no custom instructions (baseline)
- `optimized/` — `_opt.h` kernels with custom MAC instructions

Inside each variant:

| File                          | What it does                                                                            |
| ----------------------------- | --------------------------------------------------------------------------------------- |
| `<model>.c`                 | Main inference loop — calls kernels layer by layer, reads cycle counter, prints result |
| `cnn_weights.h`             | Quantized weights baked in as C arrays                                                  |
| `ibex_cnn_params.h`         | Per-layer quantization params (multiplier, shift values)                                |
| `ibex_inputs.h`             | Test input samples baked in as C arrays                                                 |
| `Makefile`                  | Builds `.elf` → `.bin` → `.vmem` using patched RISC-V toolchain                 |
| `.elf`, `.bin`, `.vmem` | Pre-built binaries (already compiled and committed)                                     |

---

### `mpq/` — Python Quantization + DSE

| File                          | What it does                                                                                                                                                                                                                                            |
| ----------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `mpq_quantize.py`           | Core library — Brevitas PTQ/QAT, calibration.**Extended by us** for 1D: `nn.Conv1d` in `create_layer_mapping`, `_QuantAdaptiveAvgPool1d` wrapper, Conv1d in `convert_model` + `_count_layers`                                          |
| `simulate_ibex.py`          | Software simulation of Ibex's integer arithmetic in PyTorch — validates quantized model accuracy without Verilator                                                                                                                                     |
| `configure_ibex.py`         | Upstream C-code generator (cnn_weights.h / ibex_cnn_params.h / inference .c) —**2D only**, doesn't handle Conv1d. We wrote our own 1D exporter in `our_model/export_c.py` instead of extending this 1200-line file                             |
| `pareto_sols.py`            | Takes DSE sweep results (latency × accuracy), finds Pareto frontier, plots it                                                                                                                                                                          |
| `init_utils.py`             | Dataset loading utilities                                                                                                                                                                                                                               |
| `common.py`                 | Shared helpers                                                                                                                                                                                                                                          |
| `setup_env.sh`              | Activates venv, sets PYTHONPATH                                                                                                                                                                                                                         |
| `our_model/model.py`        | Our FP32 CNN1D class (4 conv blocks + GAP + 2 FC)                                                                                                                                                                                                       |
| `our_model/best_model.pt`   | Trained FP weights (1.9 MB)                                                                                                                                                                                                                             |
| `our_model/quantize.py`     | PTQ pipeline — uniform baselines + sanity probe + DSE sweep modes                                                                                                                                                                                      |
| `our_model/export_c.py`     | **Our 1D C exporter (reference/unpacked).** Folds BN into Conv1d, calibrates, extracts ints via Brevitas's `quant_weight()`, captures act scales via forward hooks, writes the three .h files for `inference_codes/crack_detection/original/` |
| `our_model/export_c_opt.py` | **Our 1D C exporter (optimized/packed).** Same as above but packs weights/biases with `combine_values()` for the custom MAC kernels. Supports `--bits b0,b1,b2,b3,b4,b5`. Outputs to `inference_codes/crack_detection/optimized/`           |

---

### End-to-End Pipeline

```
1D CNN model (PyTorch/Brevitas)
        ↓  mpq_quantize.py  (PTQ/QAT)
  cnn_weights.h + ibex_cnn_params.h
        ↓  <model>.c  (calls conv1d_opt.h kernels)
     <model>.elf  (built with patched riscv-gcc)
        ↓  Verilator simulation of extended Ibex
   cycle counts + performance counters
        ↓  pareto_sols.py
   accuracy vs latency Pareto curve  →  paper results
```

---

## CENTRALIZED RESULTS (single source of truth)

> All numbers for OUR CNN1D acoustic crack-detection model. Accuracy/F1 come from
> PTQ evaluation on the full test set (2008 samples, seeded). Cycle counts are real
> Verilator measurements of the extended Ibex (1 inference, `+ibex_tracer_enable=0`),
> post-bugfix (see "CRITICAL BUGS FIXED"). F1 is for the Cracked (minority) class.
> Speedup is vs the plain-C reference kernel run (1,385,429,862 cycles).

### 1. FP32 baseline

| Metric                                                                                  | Value  |
| --------------------------------------------------------------------------------------- | ------ |
| Accuracy                                                                                | 95.97% |
| F1 (Cracked)                                                                            | 0.8963 |
| Note: lower than the original Windows-trained 99.75% because OS-dependent `os.walk`   |        |
| ordering changes the 80/10/10 stratified split even with `random_state=42`. All quant |        |
| configs are measured against THIS FP32 baseline, not the paper's.                       |        |

### 2. Uniform-precision PTQ (accuracy/F1) + real cycles

| Config                     | Accuracy | F1 (Cracked)    | Cycles (Verilator)      | Speedup | Notes                               |
| -------------------------- | -------- | --------------- | ----------------------- | ------- | ----------------------------------- |
| FP32                       | 95.97%   | 0.8963          | — (float, not on Ibex) | —      | baseline                            |
| reference (plain C, int8)  | —       | —              | 1,385,429,862           | 1×     | toolchain validation run            |
| All-8bit `[8,8,8,8,8,8]` | 94.57%   | 0.8669          | 663,167,230             | 2.09×  | preds correct                       |
| All-4bit `[4,4,4,4,4,4]` | 94.77%   | 0.8708          | 507,250,482             | 2.73×  | preds correct                       |
| All-2bit `[2,2,2,2,2,2]` | 82.07%   | **0.000** | 398,079,818             | 3.48×  | **COLLAPSE** → always Intact |

### 3. Sensitivity probe (which layers are precision-sensitive)

| Config                                    | Accuracy | F1 (Cracked)    | Conclusion                        |
| ----------------------------------------- | -------- | --------------- | --------------------------------- |
| `[2,2,2,2,8,8]` (2-bit convs, 8-bit FC) | 82.07%   | **0.000** | convs are the bottleneck          |
| `[8,8,8,8,2,2]` (8-bit convs, 2-bit FC) | 95.92%   | **0.895** | FC head tolerates 2-bit perfectly |

### 4. DSE Pareto frontier — accuracy/F1 (full sweep: 729 configs) + real cycles

Accuracy/F1 from `dse_sweep.log` / `mpq/our_model/dse_*.npy`. "Cycles" measured where run.

| Config [b0–b5]                          | Accuracy         | F1 (Cracked)     | Cycles (Verilator)    | Speedup          |
| ---------------------------------------- | ---------------- | ---------------- | --------------------- | ---------------- |
| `[2,4,4,4,2,2]`                        | 74.10%           | 0.4821           | not measured          | —               |
| `[4,4,4,4,2,2]` **(sweet spot)** | **96.02%** | **0.8972** | **505,027,658** | **2.74×** |
| `[8,4,4,4,2,2]`                        | 96.17%           | 0.9004           | 518,529,090           | 2.67×           |
| `[4,4,8,4,2,2]`                        | 96.26%           | 0.9030           | 491,172,610           | 2.82×           |
| `[8,4,8,4,2,2]`                        | 96.31%           | 0.9039           | not measured          | —               |

### 5. Headline takeaways for the paper

- **Sweet spot `[4,4,4,4,2,2]`: 96.02% acc / 0.897 F1 at 2.74× speedup** — matches FP32 accuracy.
- **Uniform cycle scaling is clean & monotonic:** 8b 663M → 4b 507M → 2b 398M (each precision step saves ~20–25%, not 2×, due to fixed loop/memory/FSM overhead).
- **2-bit collapses** (F1=0) — acoustic IoT workload is MORE precision-sensitive than the vision models in Armeniakos et al. (which kept non-zero F1 at 2-bit). This is itself a contribution.
- **Convs dominate compute; FC precision is nearly free.** `[4,4,4,4,2,2]` (505M) ≈ all-4bit (507M) because the GAP→FC head operates on a single 256-vector. So 2-bit FC costs ~nothing and loses no accuracy → always use it.
- **Caveats:** (a) accuracy differences among 4-bit+ configs are within PTQ noise (~1–1.5pp), so don't over-rank them on accuracy alone; (b) cycle differences among the mixed 4-bit-conv configs are small (~5%) and their exact ordering doesn't cleanly track the per-MAC throughput model — per-layer cycle profiling would be needed before attributing cost to specific layers; (c) DSE `dse_cycles.npy` are FRAMEWORK ESTIMATES (~7M scale) and do NOT match real Verilator cycles (~500M scale) — use the real numbers.

### 6. Where the raw data lives

- DSE sweep: `dse_sweep.log`, `mpq/our_model/dse_{configs,accs,f1s,cycles}.npy`
- Verilator per-config output: `sim_runs/out_<config>.txt`; staged ELFs: `sim_runs/elfs/cd_<config>.elf`
- Plots: `mpq/our_model/pareto_accuracy.png`, `pareto_f1.png` (regenerate with real cycles — see §2 of "What To Do Next")

---

## OPEN INVESTIGATION: cycle-count ordering anomaly (started 2026-05-22, UNFINISHED)

### The question

On real Verilator cycles, `[4,4,8,4,2,2]` (conv3=8-bit) measured FEWER cycles (491M) than
`[4,4,4,4,2,2]` (conv3=4-bit, 505M) and all-4bit (507M). 8-bit issues MORE MAC instructions
per layer than 4-bit, so this is backwards. We profiled per-layer cycles to find out why.

### How we profiled

Temporarily instrumented `crack_detection.c` with `PCOUNT_READ(mcycle, ck[i])` checkpoints
around each layer (conv1..fc2), printing per-layer cycle deltas. Built 4 configs with
`--samples 1` (per-layer cycles are deterministic, so 1 sample suffices), ran on Verilator.
Staged ELFs: `sim_runs/elfs/prof_<config>.elf`; output: `sim_runs/prof_<config>.txt`.

### Per-layer cycle breakdown (millions, 1 inference)

| config                                                                                                  | conv1 | conv2 | conv3           | conv4 | gap  | fc1  | fc2  | total  |
| ------------------------------------------------------------------------------------------------------- | ----- | ----- | --------------- | ----- | ---- | ---- | ---- | ------ |
| `[4,4,4,4,2,2]`                                                                                       | 8.62  | 41.34 | 37.77           | 36.07 | 0.14 | 0.01 | 0.00 | 124.2M |
| `[4,4,8,4,2,2]`                                                                                       | 9.16  | 41.34 | **32.63** | 36.07 | 0.14 | 0.01 | 0.00 | 119.6M |
| `[4,4,4,4,4,4]`                                                                                       | 8.62  | 41.34 | 37.77           | 36.07 | 0.14 | 0.01 | 0.00 | 124.2M |
| `[8,8,8,8,8,8]`                                                                                       | 11.99 | 53.94 | **49.70** | 47.69 | 0.14 | 0.02 | 0.00 | 163.8M |
| (`--samples 1` totals differ from the 4-sample runs in CENTRALIZED RESULTS; use those for the paper.) |       |       |                 |       |      |      |      |        |

### Findings so far

1. **Simulation is deterministic.** Re-running the same ELF gives byte-identical mcycle
   (verified: `sim_runs/recheck_*.txt` match the originals exactly). So all differences are real, not noise.
2. **conv1 differs (8.62M vs 9.16M, 6%) between `[4,4,4,4,2,2]` and `[4,4,8,4,2,2]` even though
   conv1 is 4-bit and gets BYTE-IDENTICAL input + weights + params in both** (verified by diffing
   `ibex_inputs.h`, F1/F2, MV1/SV1/MV2/SV2 — all identical). The ONLY difference between the two
   ELFs is the downstream conv3 kernel (8b vs 4b), which shifts code/data addresses. With identical
   code+data and a deterministic, cacheless (single-cycle SRAM) core, the remaining explanation is
   **instruction-fetch alignment**: Ibex is RV32IMC (16-bit compressed instrs), so shifting conv1's
   loop to a different fetch alignment changes per-iteration fetch cost by ~a cycle, accumulating over
   millions of iterations. CONCLUSION: small (~few %) per-layer cycle differences between configs are
   partly **binary-layout artifacts**, NOT pure algorithmic cost.
3. **conv3's 52% swing is NOT yet explained.** Same 8-bit conv3 kernel: 32.63M (fed 4-bit conv2
   output, in `[4,4,8,4,2,2]`) vs 49.70M (fed 8-bit conv2 output, in all-8bit). 52% is far too big
   for alignment. Two ELFs differ in BOTH alignment AND conv3 input data. The multiplier datapath
   (`mult_16_bits.sv`, `mul_add_block.sv`) is purely combinational/fixed-latency — no data-dependent
   path found in RTL — yet the cycles differ. UNRESOLVED.

### NEXT STEP (the definitive test) — do this first next session

Run the SAME ELF on TWO different input samples (same code+alignment, only data differs) and compare
conv3 cycles. If they differ → genuine data-dependent MAC latency; if identical → conv3's swing is
alignment+structure, not data. Setup is HALF-DONE:

- `crack_detection.c` instrumentation is ALREADY changed to print per-layer cycles for EVERY sample
  (prefix `S<iter> LAYER <name> cyc=...`), not just sample 0. (NOTE: this is TEMPORARY profiling code
  in the committed-clean file — see "file state" below.)
- TODO: `export_c_opt.py --bits 4,4,8,4,2,2 --samples 2` (sample 0 = Cracked, sample 1 = Intact),
  rebuild, run, compare `S0 LAYER conv3` vs `S1 LAYER conv3`. Same for conv1.

### File state to clean up / be aware of next session

- `inference_codes/crack_detection/optimized/crack_detection.c` has TEMPORARY profiling
  instrumentation: `uint32_t ck[8]` + 8 `PCOUNT_READ(mcycle, ck[i])` calls + a per-sample per-layer
  print loop. The PRODUCTION (validated) version has NONE of this — just the signed-int8 logit read
  and the `Sample NN: logits=...` print. **Revert the instrumentation before any final/paper runs.**
- `inference_codes/crack_detection/optimized/` headers are currently whatever the last export left
  (8,8,8,8,8,8 --samples 1). Regenerate for whatever config you run next.
- `mcycle` is read via the `PCOUNT_READ(name, dst)` macro in `simple_system_common.h` (`csrr dst, name`).

### Practical takeaway for the paper (already reflected in CENTRALIZED RESULTS §5 caveats)

Report measured cycles, but DON'T over-rank configs that differ by only a few % — that gap is within
binary-layout/alignment artifacts (proven) and possibly data-dependent timing (unresolved). The big
uniform trend (8b 663M > 4b 507M > 2b 398M, ~20–25% steps) dwarfs these artifacts and is solid, as is
the headline: `[4,4,4,4,2,2]` matches FP32 accuracy at ~2.7×.

---

## Progress Status (as of 2026-05-21)

### Infrastructure — COMPLETE

All toolchain installed and verified. Do not redo.

| Step                       | Status         | Notes                                                                                                                    |
| -------------------------- | -------------- | ------------------------------------------------------------------------------------------------------------------------ |
| RISC-V GNU toolchain       | **Done** | Installed at `/opt/riscv/bin/`, v15.2.0, patched with 5 custom instructions, added to PATH in `~/.bashrc`            |
| Verilator v5.008           | **Done** | Installed system-wide, verified with `verilator --version`                                                             |
| Python venv + FuseSoC      | **Done** | `.venv` at repo root, activate with `source .venv/bin/activate`                                                      |
| Ibex Simple System build   | **Done** | Binary at `extended_ibex/ibex_simple_system/build/lowrisc_ibex_ibex_simple_system_0/sim-verilator/Vibex_simple_system` |
| End-to-end pipeline verify | **Done** | Ran LeNet5 on simulator, got 825524 cycles, performance counters printed correctly                                       |
| Our model                  | **Done** | `mpq/our_model/model.py` (CNN1D class) + `mpq/our_model/best_model.pt` (trained weights, 1.9MB)                      |

### Quantization + DSE — COMPLETE

PTQ pipeline written, framework extended for 1D, uniform-bit baselines collected, sensitivity probe done, full DSE sweep done.

| Step                    | Status         | Notes                                                                                                                                                                                                                                                                                                                                                             |
| ----------------------- | -------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Extend framework for 1D | **Done** | `mpq/mpq_quantize.py`: added `nn.Conv1d` to `create_layer_mapping`, added `_QuantAdaptiveAvgPool1d` wrapper (fixes QuantTensor break at GAP — `AdaptiveAvgPool1d` strips QuantTensor state, so the wrapper re-quantizes via `QuantIdentity(bit_width=8, return_quant_tensor=True)`), updated `convert_model` + `_count_layers` to include Conv1d |
| PTQ script              | **Done** | `mpq/our_model/quantize.py` — loads dataset, splits 80/10/10 stratified (`random_state=42`), loads `best_model.pt`, uses framework's `Quant_Model` + `calibration_mode`, evaluates with accuracy + F1 (`pos_label=0`, Cracked). Supports `--mode uniform                                                                                             |
| Weight transfer fix     | **Done** | `Quant_Model` creates layers with random weights; we copy pretrained via `quant_net.load_state_dict({'sequential.' + k: v for k, v in fp_net.state_dict().items()}, strict=False)`                                                                                                                                                                            |
| Uniform baselines       | **Done** | See results table below                                                                                                                                                                                                                                                                                                                                           |
| Sensitivity probe       | **Done** | `--mode probe` runs `[2,2,2,2,8,8]` and `[8,8,8,8,2,2]` — confirmed the convs (not FC) are the precision-sensitive layers                                                                                                                                                                                                                                  |
| Full DSE sweep          | **Done** | All 729 configs evaluated. Results in `dse_sweep.log` and `mpq/our_model/dse_{configs,accs,f1s,cycles}.npy`. Pareto frontier identified — see table below.                                                                                                                                                                                                   |

#### Uniform-bit PTQ Results (test set, 2008 samples, seeded run)

| Config   | Accuracy | F1 (Cracked)    | Notes                                                                                                                                                                                                                                                                                                                   |
| -------- | -------- | --------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| FP32     | 95.97%   | 0.8963          | Baseline. Lower than original Windows-trained 99.75% —`os.walk` ordering differs between OSes, so our 80/10/10 stratified split picks a different test set even with `random_state=42`. Sort hints added but exact reproduction not possible. We measure all quant configs against THIS baseline, not the paper's. |
| All-8bit | 94.57%   | 0.8669          | ~1.4pp drop from FP32                                                                                                                                                                                                                                                                                                   |
| All-4bit | 94.77%   | 0.8708          | ~1.2pp drop from FP32 — comparable to 8-bit                                                                                                                                                                                                                                                                            |
| All-2bit | 82.07%   | **0.000** | Collapses to always predicting Intact (majority class, 82% of test set). 2-bit weights can't preserve crack-discriminative features.                                                                                                                                                                                    |

#### Sensitivity Probe Results — KEY INSIGHT FOR THE PAPER

| Config                                    | Accuracy | F1 (Cracked)    | What it tells us                                                       |
| ----------------------------------------- | -------- | --------------- | ---------------------------------------------------------------------- |
| `[2,2,2,2,8,8]` (2-bit convs, 8-bit FC) | 82.07%   | **0.000** | Same collapse as all-2bit →**convs are the bottleneck**         |
| `[8,8,8,8,2,2]` (8-bit convs, 2-bit FC) | 95.92%   | **0.895** | Essentially FP32 quality →**FC head tolerates 2-bit perfectly** |

This is a **load-bearing paper result**: precision sensitivity is concentrated in the conv feature extractors. The 2-bit collapse is also a contribution — vision models in Armeniakos et al. still achieved non-zero F1 at 2-bit; our acoustic IoT workload is more precision-sensitive.

#### DSE Pareto Frontier Results (2026-05-21) — KEY PAPER RESULTS

Full log: `dse_sweep.log`. NumPy arrays: `mpq/our_model/dse_{configs,accs,f1s,cycles}.npy`.

| Config [b0–b5]   | Accuracy         | F1 (Cracked)     | Est. Cycles | Notes                                                 |
| ----------------- | ---------------- | ---------------- | ----------- | ----------------------------------------------------- |
| `[2,4,4,4,2,2]` | 74.10%           | 0.4821           | 6,925,192   | Low-accuracy point, Pareto only by cycles             |
| `[4,4,4,4,2,2]` | **96.02%** | **0.8972** | 7,066,376   | **Best efficiency point — matches/beats FP32** |
| `[8,4,4,4,2,2]` | 96.17%           | 0.9004           | 7,348,744   | Marginal gain over above, +282K cycles                |
| `[4,4,8,4,2,2]` | 96.26%           | 0.9030           | 9,327,368   | Conv3 at 8-bit, bigger cycle cost                     |
| `[8,4,8,4,2,2]` | 96.31%           | 0.9039           | 9,609,736   | Diminishing returns                                   |

**Key insights from DSE:**

- **`[4,4,4,4,2,2]` is the sweet spot**: 4-bit convs + 2-bit FC matches FP32 accuracy (96.02% vs 95.97%) at ~40% fewer estimated cycles than all-8bit. This is the paper's headline mixed-precision result.
- **All Pareto configs use 2-bit FC** — confirms the sensitivity probe. FC head is always safe at 2-bit.
- **Conv layer 1 (b0) can be 4-bit freely** — first conv (1→32 channels) is insensitive to quantization.
- **Est. cycles are framework estimates**, not real Verilator measurements. Real cycle counts come from Phase 2 (optimized kernels) simulation — first real measurement: `[4,4,4,4,2,2]` = 505,027,658 cycles (2.74× vs reference). Other configs still to be measured.

### Our Model Architecture (CNN1D)

- **Input:** `(B, 1, 4410)` — 1D signal, 4410 samples (0.1s at 44.1kHz)
- **4 conv layers:** 1→32→64→128→256 channels, stride-based downsampling (no max pooling)
- **Global average pooling** → 256-dim vector
- **MLP head:** 256→64→2 logits (binary: crack vs no crack)
- **Quantizable layers:** 6 (4 Conv1d + 2 Linear) → DSE space = 3⁶ = 729 configs
- **Layer-to-bit-width index mapping** (used by `quant_net = Quant_Model(fp_net, [b0,b1,b2,b3,b4,b5], ...)`):
  - `b0`: `conv_blocks[0]` Conv1d 1→32, k=64, s=4, p=32
  - `b1`: `conv_blocks[3]` Conv1d 32→64, k=32, s=2, p=16
  - `b2`: `conv_blocks[6]` Conv1d 64→128, k=16, s=2, p=8
  - `b3`: `conv_blocks[9]` Conv1d 128→256, k=8, s=2, p=4
  - `b4`: `classifier[1]` Linear 256→64
  - `b5`: `classifier[4]` Linear 64→2

### C Kernels — COMPLETE (1D versions written)

| File                                    | Status         | Notes                                                                                                                                                                                                                                                                                                                  |
| --------------------------------------- | -------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `inference_codes/common/conv1d.h`     | **Done** | Reference 1D conv kernel, plain C. Includes `conv1`, `maxpool1`, `avgpool1`, `global_avgpool1`, `flatten1`. Layouts: `inp[L][C]`, `fil[C_out][K][C_in]`, `out[L_out][C_out]`, `pad[2]={left,right}`                                                                                                  |
| `inference_codes/common/conv1d_opt.h` | **Done** | Optimized variants using custom MAC instructions. Functions:`conv1_8bits`, `conv1_8bits_1ch`, `conv1_4bits`, `conv1_4bits_1ch`, `conv1_2bits`, `conv1_2bits_1ch`, `global_avgpool1_packed`. The `_1ch` variants are for the first conv layer (1 → C_out) where the input has no channel group to pack |

#### Optimized Kernel Conventions — FULLY VERIFIED FROM RTL (neur_decoder.sv)

**Hardware semantics (nn_mac_8b = neur_decoder mode 2'b00):**

- `neur_decoder` has an `iteration` counter that auto-increments on each MAC call (resets at `neur_init`)
- Mode `2'b00`: ALL 8 a_vals slots = `input_values[iteration]` — ONE activation selected per call
- 4 consecutive `nn_mac_8b` calls with the SAME `in_cnn` use iteration=0,1,2,3 → select bytes [31:24],[23:16],[15:8],[7:0]
- Per-call result: `out_reg[l] += weight.byte[3-l] × in_cnn.byte[3-iteration]`
- After 4 calls for input group m: `out_reg[l] = Σ_{t=0..3} fil[i][k][4m+t].byte[3-l] × a_{4m+t}` ← correct full dot product
- `neur_res` packs: `compressed_out = {out_reg[0][7:0], out_reg[1][7:0], out_reg[2][7:0], out_reg[3][7:0]}` (lane 0 = MSByte)

**Weight layout — definitive (verified from configure_ibex.py + neur_decoder.sv):**

For conv1d weights `W[C_out, C_in, K]` (PyTorch format):

1. Transpose to `[C_out, K, C_in]`
2. Pad C_out to multiple of 4

```
8-bit:  fil[C_out//4][K][C_in]      fil[i][k][c]  = combine_values(W[4i:4(i+1), k, c])       # vec of 4
4-bit:  fil[C_out//4][K][C_in//2]   fil[i][k][j]  = combine_values(W[4i:4(i+1), k, 2j:2(j+1)])  # (4,2) matrix
2-bit:  fil[C_out//4][K][C_in//4]   fil[i][k][j]  = combine_values(W[4i:4(i+1), k, 4j:4(j+1)])  # (4,4) matrix
```

`f_dim = {C_out//4, K, C_in//4}` for ALL bit-widths (physical last dim = f_dim[2]×4, ×2, or ×1).

FC weights `W[C_out, C_in]` — same pattern on 2D slices:

```
8-bit:  W_packed[C_out//4][C_in]      combine_values(W[4i:4(i+1), c])
4-bit:  W_packed[C_out//4][C_in//2]   combine_values(W[4i:4(i+1), 2j:2(j+1)])  # (4,2)
2-bit:  W_packed[C_out//4][C_in//4]   combine_values(W[4i:4(i+1), 4j:4(j+1)])  # (4,4)
```

num_inputs = C_in//4, num_outputs = C_out//4 in mlp_layer_Nbits calls.

**combine_values(vec):** packs values MSB-first into a 32-bit int. div_s = 32/len(vec) bits each. Handles shapes (4,2), (4,4) with the interleaving in configure_ibex.py lines 265-292.

**Bias packing:** `B[i] = combine_values(stored_bias[4i:4(i+1)])` — 4 int8 biases per word, MSByte-first (byte[31:24]=lane0). Hardware (`neural_unit.sv` lines 144-151): on `neur_init`, each bias byte is sign-extended to 32 bits AND left-shifted by its SB field, then loaded into the lane accumulator. So biases are NOT limited to int8 — store `stored_bias = int_bias >> shift` (fits int8) and put `shift` in SB. `export_c_opt.py` `pack_bias` computes `shift = clip(floor(log2|bias|)-6, 0, 31)`. (NOTE: `neur_control_unit.sv` is dead code — do NOT use it as the HW reference.)

**SB (bias_shift_mode) packing — mode values from lenet5 SB arrays + configure_ibex.py:**

- 8-bit UINT (post-ReLU): mode = 0
- 4-bit UINT: mode = 2
- 2-bit UINT: mode = 3
- Signed input (+4 offset): 8-bit INT = 4, 4-bit INT = 6, 2-bit INT = 7
- Our model: layer 0 (first conv, signed audio input) uses mode+4; layers 1-5 use base mode
- `SB[i] = (sh0<<27)|(sh1<<20)|(sh2<<13)|(sh3<<6) | mode` where sh0..sh3 are the per-lane bias shifts (lane order matches the bias-byte order) and mode is the value above. Bias shifts are NOT zero — they are required for any layer whose biases exceed int8.

**MV (quantized_multiplier):** `MV = (q<<24)|(q<<16)|(q<<8)|q`  (same 8-bit multiplier in all 4 byte positions)

**SV (out_shift_rl):** `SV = (sh<<27)|(sh<<20)|(sh<<13)|(sh<<6)|relu_bit`  where sh=s+7. relu_bit=1 when the layer's output feeds a ReLU (next layer expects UINT8). **relu_bit MUST be 0 on the final classifier layer** — its logits are signed and ReLU would clip them to 0 and break argmax. When relu_bit=0 the HW clips to signed int8 [-128,127], so the C code must read those output bytes as signed (`(signed char)`).

**1ch input packing (first conv, C_in=1):** `inp[l][0] = (a_l & 0xFF) << 24` — single activation in MSByte. The hardware with iteration=0 picks `input_values[0]` = MSByte = the activation.

**1ch weight packing:** Pad C_in from 1 to 4 with zeros, then use the SAME general packing code. Result: `fil[i][k][0]` = actual weights packed, `fil[i][k][1..N]` = 0 (multiply zero activations, don't matter).

**FC fully_connected_opt.h function names:** `mlp_layer_8bits`, `mlp_layer_4bits`, `mlp_layer_2bits`.

### Ibex Deployment Pipeline — PHASE 1 COMPLETE, PHASE 2 VALIDATED (bugs fixed 2026-05-22)

**Strategy:** Phase 1 uses the REFERENCE (unpacked) `conv1d.h` kernels — validates the toolchain → simulation pipeline end to end. Phase 2 uses `conv1d_opt.h` with custom MAC instructions to get the speedup numbers the paper needs.

**Phase 2 status:** optimized path now produces CORRECT predictions after fixing two exporter bugs (bias int8 clipping + final-layer ReLU — see "CRITICAL BUGS FIXED" under "What To Do Next" §1). First validated config `[4,4,4,4,2,2]`: 505,027,658 cycles, predictions [0,1,0,1] all correct vs Brevitas. Remaining configs still need (re-)running.

| Step                                          | Status         | Notes                                                                                                                                                                                                                                                                                                           |
| --------------------------------------------- | -------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Python exporter                               | **Done** | `mpq/our_model/export_c.py`. Folds BN into Conv1d weights, builds Quant_Model, calibrates, extracts int weights/biases via Brevitas's `quant_weight()` API, captures per-layer input/output scales via forward hooks, writes the three .h files. Run with `python export_c.py --bits {2,4,8} --samples N` |
| `inference_codes/crack_detection/original/` | **Done** | `crack_detection.c` (orchestrates 4 convs + GAP + 2 FC using reference kernels with static global buffers — ~570 KB intermediate), `Makefile` (trivial, copied from lenet5), generated `cnn_weights.h` / `ibex_cnn_params.h` / `ibex_inputs.h`                                                       |
| ELF builds clean                              | **Done** | `make -C inference_codes/crack_detection/original` produces `crack_detection.elf` (~2 MB text from baked-in weights, ~650 KB BSS)                                                                                                                                                                           |
| Ibex sim RAM bumped to 16 MB                  | **Done** | Original 1 MB too small. Changed to 16MB (base=0x0, mask=~32'hFFFFFF, Depth=4M words). See Practical Notes below.                                                                                                                                                                                               |
| Run on Verilator                              | **Done** | 8-bit reference run completed 2026-05-22. 1,385,429,862 cycles for 1 sample.**Always add `+ibex_tracer_enable=0`** — the instruction tracer wrote an 86 GB file on the first run without this flag.                                                                                                    |
| Verify output vs Brevitas                     | **Done** | Sample 0: pred=0 (Cracked), label=0 ✓. Correct prediction validates the full quantization → C → simulation pipeline.                                                                                                                                                                                         |

#### Quantization-extraction gotchas (learned the hard way)

- Brevitas `QuantConv1d.int_weight()` doesn't exist in our version — use `.quant_weight()` which returns a QuantTensor; recover int via `(qw.value / qw.scale).round().long()`.
- `quant_bias()` requires the input activation scale at call time (Int32Bias uses `w_scale * input_scale`). Easiest: register forward hooks on each Quant layer to capture the input QuantTensor's scale, then compute `int_bias = round(float_bias / (w_scale * in_scale))` manually.
- BatchNorm1d is NOT replaced by Brevitas (no entry in `layer_mapping`), so it stays as a float op between quantized convs. The C kernel can't apply BN, so we **must fold BN into the preceding Conv1d** before quantizing. The `fold_bn_into_conv` helper in `export_c.py` does this.
- After BN folding the sequential order in conv_blocks changes from [Conv, BN, ReLU, Conv, BN, ReLU, ...] to [Conv, ReLU, Conv, ReLU, ...] — but the layer_idx walking in `convert_model` still works.
- **GAP requantization is absorbed into conv4's mul/shift.** Brevitas's `_QuantAdaptiveAvgPool1d` wrapper introduces a QuantIdentity after the pool, changing the activation scale. By using `out_scale = in_act_scales[i+1]` (the GAP wrapper's scale, NOT the ReLU output scale), we collapse the conv4 output requant + GAP requant into one step. Works because GAP averaging preserves scale.

---

## What To Do Next (next session)

### 1. Run Phase 2 optimized simulations — get real cycle counts (IN PROGRESS)

All Phase 2 code is written. For each config to measure:

```bash
source .venv/bin/activate

# Generate packed headers for a given config (e.g. the sweet spot)
python mpq/our_model/export_c_opt.py --bits 4,4,4,4,2,2 --samples 4

# Build optimized ELF
make -C inference_codes/crack_detection/optimized

# Run simulation — MUST include both flags
./extended_ibex/ibex_simple_system/build/lowrisc_ibex_ibex_simple_system_0/sim-verilator/Vibex_simple_system \
    --load-elf ./inference_codes/crack_detection/optimized/crack_detection.elf \
    +ibex_tracer_enable=0
```

Record the `Cycles:` counter from the output. Repeat for each Pareto config and for the uniform 8/4/2-bit baselines. Priority order:

1. ~~`[4,4,4,4,2,2]`~~ — **DONE (2026-05-22, post-bugfix): 505,027,658 cycles — 2.74× vs ref. Predictions [0,1,0,1] all correct, match Brevitas.**
2. `[8,8,8,8,8,8]` — all-8bit optimized baseline (pre-bugfix run was 665,355,926 cycles but predictions were WRONG — must re-run after the bias-shift + final-ReLU fixes below)
3. `[4,4,8,4,2,2]` and `[8,4,4,4,2,2]` — other Pareto points
4. `[2,2,2,2,2,2]` — all-2bit (expected collapse, but cycle count still useful)

**Measured cycle counts (all post-bugfix, real Verilator, 1 sample of inference):**

| Config                             | Cycles                | Speedup vs ref   | Predictions (samples 0,1,2 / labels 0,1,0) |
| ---------------------------------- | --------------------- | ---------------- | ------------------------------------------ |
| reference (plain C, 8-bit)         | 1,385,429,862         | 1× (baseline)   | correct                                    |
| `[8,8,8,8,8,8]` opt              | 663,167,230           | **2.09×** | 0,1,0 ✓ all correct                       |
| `[4,4,4,4,4,4]` opt              | 507,250,482           | **2.73×** | 0,1,0 ✓ all correct                       |
| `[4,4,4,4,2,2]` opt (sweet spot) | **505,027,658** | **2.74×** | 0,1,0,1 ✓ all correct                     |
| `[4,4,8,4,2,2]` opt              | 491,172,610           | **2.82×** | 0,1,0 ✓ all correct                       |
| `[8,4,4,4,2,2]` opt              | 518,529,090           | **2.67×** | 0,1,0 ✓ all correct                       |
| `[2,2,2,2,2,2]` opt              | 398,079,818           | **3.48×** | 1,1,1 ✗**COLLAPSE (all Intact)**    |

ELFs staged under `sim_runs/elfs/cd_<config>.elf`; raw sim output under `sim_runs/out_<config>.txt`.

**Key findings (2026-05-22, batch run):**

- **2-bit collapses** — predicts Intact for everything (matches PTQ all-2bit F1=0). Fastest (3.48×) but useless.
- **`[4,4,4,4,2,2]` ≈ all-4bit in cycles** (505M vs 507M). The convs dominate compute, so 2-bit-vs-4-bit FC barely changes timing. The mixed config's value is NOT speed-over-4bit — it's that 2-bit FC is free accuracy-wise (DSE-confirmed), so nothing is lost.
- **The precision/efficiency knee:** 4-bit convs give ~2.7× speedup AND match FP32 accuracy; dropping convs to 2-bit gives 3.5× but destroys accuracy. This is the paper's core tradeoff story.

**Note on speedup:** measured ~2.1× (8b) / ~2.7× (4b) / ~3.5× (2b) vs theoretical 4×/8×/16×. The gap is real — the neural unit FSM has multi-cycle overhead, plus loop control and memory loads are unchanged. Use measured values in the paper, not theoretical. (The two bugs below corrupted outputs but not timing, so pre-bugfix cycle counts were already valid.)

### CRITICAL BUGS FIXED in the optimized path (2026-05-22)

Two bugs made every optimized run produce wrong predictions (class-1 logit stuck at 0, everything predicted Cracked). Both fixed in `export_c_opt.py` (+ `crack_detection.c`):

1. **Bias int8 clipping.** `pack_bias` was clipping integer biases to int8 [-128,127]. Conv2/3/4 have biases up to ±3432 (52–236 of each layer's biases out of range), so the conv feature extractor was fed garbage. **The hardware DOES support large biases** via a per-channel left-shift: `neural_unit.sv` lines 144-151 load each bias byte sign-extended AND `<< SB[shift_field]`. Fix: `pack_bias` now computes `shift = clip(floor(log2|bias|)-6, 0, 31)`, stores `bias>>shift` as int8, and `make_sb` packs the shift into SB bits[31:6] (lane0<<27, lane1<<20, lane2<<13, lane3<<6) | mode. Mirrors `configure_ibex.py` lines 64-71 + 402-415.
2. **ReLU on the final classifier layer.** `make_sv` defaulted `relu=True` for all 6 layers. The final logits are signed/negative, so ReLU clipped them to 0 and destroyed the argmax. Fix: `SV = [make_sv(shift_vals[i], relu=(i != 5)) ...]` (no ReLU on layer 5), and `crack_detection.c` reads the final two output bytes as **signed int8** (`(signed char)`) for the comparison.

**CORRECTION to an earlier note:** the claim that "the shift fields in SB bits[31:6] are NOT applied — only mode[2:0] is used" was based on `neur_control_unit.sv`, which is **dead code**. The ALU (`ibex_ex_block.sv:184`) instantiates `neural_unit`, which DOES apply the bias shift. Always read `neural_unit.sv` for true HW behavior, not `neur_control_unit.sv`.

### 2. ~~Finalize Pareto plot with real cycle counts~~ — DONE (2026-05-22)

`mpq/our_model/plot_pareto.py` rewritten to use the 6 REAL Verilator cycle counts (accuracy/F1 pulled from `dse_*.npy` for consistency). Each point labeled with its config + speedup, Pareto frontier highlighted (stars), FP32 reference line, cluster labels fanned out with leader lines. Produces `pareto_accuracy.png` + `pareto_f1.png`.

- Pareto frontier (by measured cycles): `[2,2,2,2,2,2]` (398M, 82%) → `[4,4,8,4,2,2]` (491M, 96.26%). NOTE: `[4,4,8,4,2,2]` measured cheaper than `[4,4,4,4,2,2]`/all-4bit, so on raw measured cycles it dominates the cluster — but the ~5% spread among 4-bit-conv configs is within the "ordering doesn't track throughput model" caveat (see CENTRALIZED RESULTS §5). For the paper narrative, `[4,4,4,4,2,2]` is still the clean headline (uniform 4-bit convs + free 2-bit FC).
- To add more measured points later: append to the `MEASURED` dict in `plot_pareto.py` (accuracy/F1 auto-looked-up from DSE arrays).

### 3. ~~Phase 2 infrastructure~~ — DONE (2026-05-22)

- `mpq/our_model/export_c_opt.py` — generates packed headers for optimized kernels
- `inference_codes/common/conv1d_opt.h` — added `global_avgpool1_packed`
- `inference_codes/crack_detection/optimized/crack_detection.c` — `#if BITS_CONVn` dispatch
- `inference_codes/crack_detection/optimized/Makefile`

### 4. ~~Phase 1 validation~~ — DONE (2026-05-22)

8-bit reference run: 1,385,429,862 cycles, pred=0=label ✓

### 5. ~~Full DSE sweep~~ — DONE (2026-05-21)

Results in `dse_sweep.log` and `mpq/our_model/dse_*.npy`.

### 6. ~~Preliminary Pareto plot~~ — DONE (2026-05-21)

`mpq/our_model/plot_pareto.py` → `pareto_accuracy.png`, `pareto_f1.png`. Uses estimated cycles; needs real cycles from step 1 above.

---

## Dataset — Specimens

Location: `Specimens/` in repo root. Full structure documented in `Specimens/SPECIMENS_STRUCTURE.md`.

### What it is

Acoustic hammer-impact recordings from 6 concrete specimens (400×100×100 mm blocks), each with an artificial diagonal crack. A microphone recorded hammer strikes along measurement lines; recordings were segmented into individual WAV files — one WAV = one hammer hit.

### WAV file format

- Duration: ~0.20 seconds
- Sample rate: 22,050 Hz
- Samples per file: **4,410** — matches the model input `(B, 1, 4410)` exactly

### Labels

Labels are determined by measurement position relative to the crack:

- **Cracked:** positions C02 and C04 only (close enough to be acoustically affected)
- **Intact:** positions C06, C08, C10, N02–N10 (too far from crack, or on intact side)

### Folder layout

Two views of the same data:

- `Class_sounds/Cracked/` and `Class_sounds/Intact/` — pre-organized by label, use this for training/calibration
- `Split_sounds/` — all positions per specimen together, use for feature extraction pipelines

### Data counts

| Class           | Files             |
| --------------- | ----------------- |
| Cracked         | ~1,800            |
| Intact          | ~8,236            |
| **Total** | **~10,036** |

**Important:** Dataset is heavily imbalanced (~1:4.5 cracked:intact). Report per-class accuracy or F1 in the paper, not just overall accuracy.

### Specimen naming

`specimen_A_B` where A = series (1=~40mm crack depth, 2=~20mm crack depth), B = specimen number (1/2/3 = 0.2/0.4/0.6mm crack width).

---

## Practical Notes

- Always activate `.venv` before running FuseSoC or any Python scripts: `source .venv/bin/activate`
- **ML packages (torch, brevitas, etc.) are NOT in `.venv` by default** — only FuseSoC/Ibex deps are there. If you get `ModuleNotFoundError: No module named 'torch'`, install with: `.venv/bin/pip install --use-pep517 torch==2.3.1 torchvision==0.18.1 scikit-learn==1.5.0 matplotlib==3.9.0 torchinfo librosa git+https://github.com/Xilinx/brevitas`. These may need reinstalling after a fresh WSL session if the venv was cleaned.
- Keep all files in the Linux filesystem (`~/ibex_mixed_precision/`), not under `/mnt/c/`
- Verilator must be exactly v5.008 — other versions may break the FuseSoC build
- The Ibex simulator binary full path: `extended_ibex/ibex_simple_system/build/lowrisc_ibex_ibex_simple_system_0/sim-verilator/Vibex_simple_system`
- **ALWAYS use `--load-elf <path.elf>` to load programs, NEVER `--meminit=ram,<path.elf>`.** The `--meminit` path uses `FlattenElfFile()` which writes ELF data starting at word offset 0. With our 16MB RAM (Aw=22, CPU uses bits[23:2] as word index), address 0x100000 maps to word 262144 — but `--meminit` writes it to word 0. The `--load-elf` path uses `LoadElfToMemories()` which correctly computes `lo_word = (paddr - mem_base) / 4 = 262144` and writes to the right place. The old 1MB RAM "magically" worked with `--meminit` because Aw=18 stripped bit 20 of the address, making 0x100000 map to word 0.
- When running `quantize.py` from a session that may have cd'd elsewhere, **use absolute paths** for both the venv activate and the script. The relative `source .venv/bin/activate` will silently fail if cwd isn't repo root.
- Python stdout is fully buffered when redirected to file — output won't appear until 8KB+ accumulates or process ends. This is normal. Verify the process is alive with `ps aux | grep quantize.py` before assuming it's hung.
- **Ibex simulator RAM is now 16 MB** (base=0x0, was 1 MB originally). THREE places stay in sync:
  1. `extended_ibex/ibex_simple_system/examples/simple_system/ibex_simple_system_main.cc` — second arg: `4 * 1024 * 1024` (num_words = 4M → 16MB).
  2. `extended_ibex/ibex_simple_system/examples/simple_system/rtl/ibex_simple_system.sv` line ~103-104: `cfg_device_addr_base[Ram] = 32'h0` and `cfg_device_addr_mask[Ram] = ~32'hFFFFFF` (16MB region, base MUST be 0 for AND-mask alignment).
  3. Same file line ~267 — `.Depth(16*1024*1024/4)` (4M words).
- After editing simulator source, rebuild with: `cd extended_ibex/ibex_simple_system && fusesoc --cores-root=. run --target=sim --setup --build lowrisc:ibex:ibex_simple_system --RV32E=0 --RV32M=ibex_pkg::RV32MSingleCycle`. If make says "up to date" but you know files changed, `rm -rf build/lowrisc_ibex_ibex_simple_system_0/sim-verilator/V* build/lowrisc_ibex_ibex_simple_system_0/sim-verilator/obj_dir` then re-make.
- Linker script (`inference_codes/common/link.ld`) has RAM ORIGIN=0x100000 LENGTH=0x750000. Boot address 0x100000 is within the 16MB (0x0–0xFFFFFF) RAM region.
- Reference kernels (no custom MAC) are **very slow** in Verilator — full inference on one 4410-sample input takes 10s of minutes. For pipeline validation use `--samples 1`. For real cycle measurements, use the optimized kernels (Phase 2).
- **`ibex_simple_system.log` was the 80 GB culprit.** The `simulator_ctrl` peripheral writes every UART character (all `printf` output from the C program) to a log file. We changed `LogName` to `"/dev/stdout"` in `ibex_simple_system.sv` so output goes to terminal instead of a file. This change requires a Verilator rebuild. Also **never send SIGUSR1** to enable waveform tracing during long inference runs — `.vcd` dump files grow just as fast.
- **`trace_core_00000000.log` is another size bomb.** The Ibex instruction tracer runs by default and wrote an 86 GB trace during the first 8-bit reference-kernel run. **ALWAYS pass `+ibex_tracer_enable=0`** to the simulator to disable it. The full safe run command is: `./Vibex_simple_system --load-elf <file.elf> +ibex_tracer_enable=0`
- **Last printed line is lost when redirecting sim stdout to a file** (`> out.txt`). The simulator's stdout is fully buffered for regular files, and it doesn't flush the final buffer on `$finish`, so the last sample's print can be cut mid-line (`Sample Terminating...`). Cosmetic only — inference and cycle counts are unaffected. To capture every line, pipe through `tee` (line-buffered): `... +ibex_tracer_enable=0 2>&1 | tee out.txt`, or wrap with `stdbuf -oL`. Parallel batch runs: `cmd 2>&1 | tee out.txt &` works.
- **Parallel sims are safe on this box (12 cores, ~7.7 GB RAM).** Each Verilator sim is single-threaded (~9 MB binary + tiny working set), so 5-6 in parallel is fine. With tracer off and no file-size bombs, the historical WSL-crash risk (disk from trace/log files) does not apply. Conflict to avoid: all configs share `crack_detection/optimized/` headers+ELF, so build each ELF sequentially into `sim_runs/elfs/cd_<config>.elf` first, THEN run the sims in parallel.
- **WSL disk space:** The main size offenders are `/opt/riscv/` (2.4 GB, needed), `/home/ahmed/.cache/pip/` (2.9 GB, run `pip cache purge` after venv installs), `/home/ahmed/.cache/ccache/` (814 MB, run `ccache --clear` if tight), and the Verilator build dir (~100-200 MB, can delete when not actively simulating). The `mpq/mcunet_vww/dataset/` (375 MB) is an upstream dataset we don't use.
