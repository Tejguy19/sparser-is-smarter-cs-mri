"""Shared dark 'reading-room' figure style."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BG = '#000000'; FG = '#EDEDED'; MUTED = '#9A9A9A'
PI = '#FFA94D'      # orange: parallel imaging (SENSE)
GR = '#FFD43B'      # yellow: GRAPPA
CS = '#4DD4FF'      # cyan: compressed sensing
L1 = '#C77DFF'      # violet: sparsity prior on a regular mask
ERR = 'magma'

plt.rcParams.update({
    'figure.facecolor': BG, 'axes.facecolor': BG, 'savefig.facecolor': BG,
    'text.color': FG, 'axes.labelcolor': FG, 'xtick.color': FG, 'ytick.color': FG,
    'axes.edgecolor': MUTED, 'font.family': 'DejaVu Sans', 'font.size': 12,
    'axes.titlesize': 13, 'axes.titleweight': 'bold', 'legend.frameon': False,
})

HEADCROP = (slice(6, 234), slice(32, 208))   # crop full 240x240 images to the head

def img(ax, a, title=None, vmax=None, cmap='gray', color=FG, crop=True):
    if crop and a.shape == (240, 240):
        a = a[HEADCROP]
    ax.imshow(a, cmap=cmap, vmin=0, vmax=vmax, interpolation='nearest')
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values(): s.set_visible(False)
    if title: ax.set_title(title, color=color, fontsize=12, pad=6)

def finish(fig, path, title=None, foot='Original simulation for this exhibit.'):
    if title: fig.suptitle(title, color=FG, fontsize=16, fontweight='bold', y=0.985)
    if foot: fig.text(0.5, 0.012, foot, ha='center', color=MUTED, fontsize=9)
    fig.savefig(path, dpi=150)
    plt.close(fig)
