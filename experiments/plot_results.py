"""Generate supplementary figures from the recorded per-run metrics."""
import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

out = Path('results')
with (out / 'metrics.csv').open() as f:
    rows = list(csv.DictReader(f))
shots = [1, 5, 20, 100]

def value(seed, shot, rep, method='hebbian_centroid'):
    return float(next(r['accuracy'] for r in rows if int(r['seed']) == seed and int(r['shots']) == shot and r['representation'] == rep and r['method'] == method))

fig, axes = plt.subplots(1, 4, figsize=(12, 3.8), sharey=True)
for ax, shot in zip(axes, shots):
    for seed in range(5):
        vals = [value(seed, shot, rep) for rep in ('pixels', 'random', 'pretrained')]
        ax.plot(range(3), vals, marker='o', alpha=.7, label=f'Seed {seed}')
    ax.set_xticks(range(3), ['Pixels', 'Random', 'Pretrained'], rotation=30, ha='right')
    ax.set_title(f'{shot} example(s) / class')
    ax.grid(axis='y', alpha=.2)
axes[0].set_ylabel('Target test accuracy')
axes[0].set_ylim(0, 1.05)
fig.suptitle('Hebbian readout: matched comparisons for each seed')
fig.tight_layout()
fig.savefig(out / 'paired_seeds.png', dpi=180)
fig.savefig(out / 'paired_seeds.pdf')
plt.close(fig)

fig, ax = plt.subplots(figsize=(7, 4.5))
for rep, marker in [('pixels', 'o'), ('random', 's')]:
    diffs = np.array([[value(seed, shot, 'pretrained') - value(seed, shot, rep) for seed in range(5)] for shot in shots])
    ax.plot(shots, diffs.mean(axis=1), marker=marker, label=f'Pretrained − {rep}')
    for i, shot in enumerate(shots):
        ax.scatter(np.full(5, shot), diffs[i], alpha=.5, s=22)
ax.axhline(0, color='black', linewidth=1)
ax.set_xscale('log'); ax.set_xticks(shots, labels=shots)
ax.set_xlabel('Labeled target examples per class')
ax.set_ylabel('Paired difference in accuracy')
ax.set_title('Hebbian readout: effect relative to controls')
ax.grid(alpha=.2); ax.legend(); fig.tight_layout()
fig.savefig(out / 'paired_differences.png', dpi=180)
fig.savefig(out / 'paired_differences.pdf')
plt.close(fig)
