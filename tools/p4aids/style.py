"""One plotting style for every figure in the P4AIDS report."""
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

INK = '#2C3E50'
GREY = '#8A97A3'
BLUE = '#2E86C1'
NAVY = '#1B2A41'
ORANGE = '#F39C12'
TEAL = '#16A085'
RED = '#E74C3C'
LEVEL_COLORS = [TEAL, BLUE, NAVY]  # stride 8, 16, 32

# P4AIDS_FIG_SCALE > 1 enlarges every font, e.g. for slides.
import os  # noqa: E402
_K = float(os.environ.get('P4AIDS_FIG_SCALE', '1'))

plt.rcParams.update({
    'font.family': ['Calibri', 'DejaVu Sans'],
    'font.size': 12 * _K,
    'axes.titlesize': 13 * _K,
    'axes.titleweight': 'bold',
    'axes.labelsize': 12 * _K,
    'legend.fontsize': 11 * _K,
    'text.color': INK,
    'axes.labelcolor': INK,
    'xtick.color': INK,
    'ytick.color': INK,
    'axes.edgecolor': '#B8C4CE',
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.grid': True,
    'grid.alpha': 0.3,
    'savefig.dpi': 200,
    'savefig.bbox': 'tight',
    'xtick.labelsize': 11 * _K,
    'ytick.labelsize': 11 * _K,
})


def save(fig, path):
    fig.savefig(path)
    plt.close(fig)
    print('wrote', path)
