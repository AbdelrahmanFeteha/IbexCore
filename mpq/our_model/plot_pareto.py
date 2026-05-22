"""
Pareto frontier plots (accuracy/F1 vs REAL Verilator cycles) for the configs we
actually ran on the extended Ibex. Accuracy/F1 are pulled from the DSE arrays so
they stay consistent with the full sweep; cycle counts are the measured values
from sim_runs/out_<config>.txt (see CENTRALIZED RESULTS in CLAUDE.md).

Earlier versions plotted all 729 configs against FRAMEWORK-ESTIMATED cycles
(~7M scale), which do not match real Verilator cycles (~500M scale). This script
uses only measured points so the x-axis is real.
"""
import os
import numpy as np
import matplotlib.pyplot as plt

base = os.path.dirname(__file__)

# --- Real measured Verilator cycle counts (1 inference, post-bugfix) ---
# config tuple -> cycles. Source: sim_runs/out_<config>.txt
MEASURED = {
    (8, 8, 8, 8, 8, 8): 663_167_230,
    (4, 4, 4, 4, 4, 4): 507_250_482,
    (2, 2, 2, 2, 2, 2): 398_079_818,
    (4, 4, 4, 4, 2, 2): 505_027_658,
    (4, 4, 8, 4, 2, 2): 491_172_610,
    (8, 4, 4, 4, 2, 2): 518_529_090,
}
REFERENCE_CYCLES = 1_385_429_862   # plain-C reference kernel run

FP32_ACC = 95.97   # %
FP32_F1  = 89.63   # % (0.8963)

# --- Pull accuracy/F1 for these configs from the DSE arrays (consistency) ---
configs = np.load(os.path.join(base, 'dse_configs.npy'))
accs    = np.load(os.path.join(base, 'dse_accs.npy'))
f1s     = np.load(os.path.join(base, 'dse_f1s.npy'))

rows = []
for cfg, cyc in MEASURED.items():
    mask = np.all(configs == np.array(cfg), axis=1)
    if not mask.any():
        print(f"WARNING: {cfg} not found in DSE arrays, skipping")
        continue
    i = np.where(mask)[0][0]
    rows.append({
        'cfg': cfg,
        'label': '[' + ','.join(map(str, cfg)) + ']',
        'cycles_M': cyc / 1e6,
        'speedup': REFERENCE_CYCLES / cyc,
        'acc': accs[i] * 100,
        'f1':  f1s[i] * 100,
    })

rows.sort(key=lambda r: r['cycles_M'])


def pareto_mask(xs, ys):
    """Pareto-optimal = minimize x (cycles), maximize y (metric)."""
    n = len(xs)
    keep = [True] * n
    for a in range(n):
        for b in range(n):
            if a == b:
                continue
            # b dominates a: no worse on both, strictly better on at least one
            if xs[b] <= xs[a] and ys[b] >= ys[a] and (xs[b] < xs[a] or ys[b] > ys[a]):
                keep[a] = False
                break
    return keep


# Manual label offsets (in points) so the tight mixed-config cluster fans out
# into whitespace with leader lines instead of overlapping.
LABEL_OFFSETS = {
    (2, 2, 2, 2, 2, 2): (12, 10),
    (8, 8, 8, 8, 8, 8): (-78, 10),
    (4, 4, 8, 4, 2, 2): (-95, -55),
    (4, 4, 4, 4, 2, 2): (-25, -90),
    (4, 4, 4, 4, 4, 4): (40, -120),
    (8, 4, 4, 4, 2, 2): (55, -55),
}


def make_plot(metric_key, fp_value, ylabel, title, outfile):
    xs = np.array([r['cycles_M'] for r in rows])
    ys = np.array([r[metric_key] for r in rows])
    keep = pareto_mask(xs, ys)

    fig, ax = plt.subplots(figsize=(8.5, 6))

    # FP32 reference line
    ax.axhline(fp_value, ls='--', color='green', lw=1.3, alpha=0.8,
               label=f'FP32 ({fp_value:.2f})')

    # Pareto frontier line (sorted by cycles)
    par_idx = [i for i in range(len(rows)) if keep[i]]
    par_idx.sort(key=lambda i: xs[i])
    if len(par_idx) > 1:
        ax.plot(xs[par_idx], ys[par_idx], '-', color='crimson', lw=1.5,
                alpha=0.7, zorder=2, label='Pareto frontier')

    # All measured points + fanned-out labels with leader lines
    for i, r in enumerate(rows):
        is_par = keep[i]
        ax.scatter(xs[i], ys[i],
                   s=150 if is_par else 85,
                   c='crimson' if is_par else 'steelblue',
                   marker='*' if is_par else 'o',
                   edgecolors='black', linewidths=0.6, zorder=3)
        dx, dy = LABEL_OFFSETS.get(r['cfg'], (8, 6))
        ax.annotate(f"{r['label']}  {r['speedup']:.2f}x",
                    (xs[i], ys[i]), textcoords='offset points',
                    xytext=(dx, dy), fontsize=8, color='black',
                    arrowprops=dict(arrowstyle='-', color='gray', lw=0.6,
                                    shrinkA=0, shrinkB=3))

    ax.set_xlabel('Cycles (millions, 1 inference on extended Ibex)')
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, ls=':', alpha=0.5)
    ax.legend(loc='lower right', fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(base, outfile), dpi=150)
    plt.close(fig)
    print(f"Saved {outfile}")


print("Measured configs (sorted by cycles):")
for r in rows:
    print(f"  {r['label']:18s}  {r['cycles_M']:8.1f}M  {r['speedup']:.2f}x  "
          f"acc={r['acc']:.2f}%  F1={r['f1']:.2f}")

make_plot('acc', FP32_ACC, 'Accuracy (%)',
          'Accuracy vs latency (real Verilator cycles)', 'pareto_accuracy.png')
make_plot('f1', FP32_F1, 'F1 — Cracked class (%)',
          'F1 vs latency (real Verilator cycles)', 'pareto_f1.png')
