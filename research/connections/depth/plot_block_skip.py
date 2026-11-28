"""Plot full-depth and late-layer sensitivity on the original CE scale."""
import csv
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def plot(folder):
    with (folder/'block-skip.csv').open() as f:
        rows = list(csv.DictReader(f))
    fig, axes = plt.subplots(2, 1, figsize=(10, 6), layout='constrained')
    for ax, start in zip(axes, (1, 97)):
        for model, label, color in [('vanilla', 'Vanilla', '#416a9c'), ('static', 'Static Chord', '#a54032')]:
            selected = [r for r in rows if r['model'] == model and int(r['block']) >= start]
            x = [int(r['block']) for r in selected]
            assert x == list(range(start, 129))
            ax.plot(x, [float(r['delta_ce']) for r in selected], color=color, lw=1.6, label=label)
            ax.fill_between(x, [float(r['ci95_low']) for r in selected], [float(r['ci95_high']) for r in selected],
                            color=color, alpha=.14)
        ax.axhline(0, lw=.8, color='#666666', linestyle='--')
        ax.set(xlim=(start,128), ylabel='Change in validation CE')
        ax.grid(axis='y', alpha=.15)
    axes[0].set_title('Skipping one block in a trained 128-layer model')
    axes[0].legend()
    axes[1].set(title='Final 32 blocks', xlabel='Skipped block (1-based)')
    fig.savefig(folder/'block-skip.png', dpi=160)
    plt.close(fig)


if __name__ == '__main__':
    plot(Path(sys.argv[1]))
