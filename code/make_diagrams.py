"""Teaching diagrams and animations for the exhibit (Figs 1, 6, 8, 23-28).
Run after run_benchmark.py. Everything is drawn from this repository's own
simulation or written as text; nothing is copied from other sources."""
import numpy as np, json, pywt
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from PIL import Image
from style import *
from phantom import make_object, coil_maps_recon
from recon import F, Fh, crop_k, acquire, cs_recon, coil_combine

OUT = '../figures/'
d = np.load('results/recons.npz'); B = json.load(open('results/benchmark.json'))
truth, head = d['truth'], d['head']
ab = np.abs; VM = float(ab(truth).max())
netR = {int(R): v['net_R'] for R, v in B['R'].items()}
LC = (slice(152, 196), slice(128, 182))


def box(ax, x, y, w, h, text, col, size=13, weight='normal', fc='#111111'):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.01,rounding_size=0.02',
                                fc=fc, ec=col, lw=2, transform=ax.transAxes))
    ax.text(x + w/2, y + h/2, text, ha='center', va='center', color=FG, fontsize=size,
            fontweight=weight, transform=ax.transAxes, wrap=True)


def arrow(ax, x0, y0, x1, y1, col=MUTED):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle='-|>', mutation_scale=22,
                                 color=col, lw=2, transform=ax.transAxes))


def blank(figsize=(10.24, 7.0)):
    fig = plt.figure(figsize=figsize); ax = fig.add_axes([0, 0, 1, 1]); ax.set_axis_off()
    return fig, ax


# ---------- Fig 1: the three ingredients ----------
fig = plt.figure(figsize=(10.24, 6.2))
coeffs = pywt.wavedec2(ab(truth), 'db4', level=3)
arr, _ = pywt.coeffs_to_array(coeffs)
m8 = d['mask_vd_R8']
panels = [(np.log1p(ab(arr)*20), '1  Sparsity', 'A few large wavelet\ncoefficients carry the image'),
          (m8.astype(float), '2  Incoherent sampling', 'Random gaps, dense centre:\naliasing becomes faint haze'),
          (ab(d['cs_R8']), '3  Iterative reconstruction', 'Keep measured data, shrink\nsmall coefficients, repeat')]
for j, (a, t, sub) in enumerate(panels):
    ax = fig.add_axes([0.03 + j*0.325, 0.2, 0.29, 0.58])
    img(ax, a, None, None if j < 2 else VM)
    fig.text(0.03 + j*0.325 + 0.145, 0.86, t, ha='center', color=CS, fontsize=15, fontweight='bold')
    fig.text(0.03 + j*0.325 + 0.145, 0.08, sub, ha='center', color=FG, fontsize=12)
fig.text(0.5, 0.955, 'Compressed sensing needs all three ingredients', ha='center', color=FG, fontsize=17, fontweight='bold')
fig.text(0.5, 0.012, 'PI fills the gaps from coil geometry; CS fills them from image structure. Products combine both.',
         ha='center', color=MUTED, fontsize=11)
fig.savefig(OUT + 'Fig01_three_ingredients.png', dpi=150); plt.close(fig)

# ---------- Fig 6: animation of the CS loop (GIF) ----------
xf, Sf, _ = make_object(); S = coil_maps_recon(head); kc = crop_k(F(Sf*xf))
k8 = acquire(kc, m8, B['sigma'], seed=18)
its = [1, 2, 3, 5, 8, 12, 20, 35, 60, 100]
_, hist = cs_recon(k8, S, m8, B['R']['8']['cs']['lam'], 100, record=its)
frames = []
for it, h in zip(its, hist):
    fig = plt.figure(figsize=(6.4, 3.6))
    for j, (a, t) in enumerate([(ab(h), f'CS, iteration {it}'), (ab(ab(h) - ab(truth))*5, 'Error x5')]):
        ax = fig.add_axes([0.02 + j*0.49, 0.03, 0.47, 0.82])
        img(ax, a, t, VM, cmap='gray' if j == 0 else ERR, color=CS if j == 0 else FG)
    fig.canvas.draw(); frames.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3])); plt.close(fig)
frames[0].save(OUT + 'Fig06_cs_loop.gif', save_all=True, append_images=frames[1:],
               duration=[500]*(len(frames)-1) + [2500], loop=0, optimize=True)

# ---------- Fig 8: animated sweep, SENSE vs CS ----------
frames = []
for R in [2, 4, 6, 8, 12]:
    fig = plt.figure(figsize=(6.4, 3.6))
    for j, (key, nm, col) in enumerate([('sense', 'SENSE', PI), ('cs', 'CS', CS)]):
        ax = fig.add_axes([0.02 + j*0.49, 0.03, 0.47, 0.82])
        img(ax, ab(d[f'{key}_R{R}']), f'{nm}  R = {netR[R]:.1f}', VM, color=col)
    fig.canvas.draw(); frames.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3])); plt.close(fig)
frames[0].save(OUT + 'Fig08_sweep.gif', save_all=True, append_images=frames[1:], duration=1200, loop=0, optimize=True)

# ---------- Fig 23: artefact atlas ----------
m12 = d['mask_vd_R12']; k12 = acquire(kc, m12, B['sigma'], seed=22)
cs_strong, _ = cs_recon(k12, S, m12, B['R']['12']['cs']['lam']*20, 100)
atlas = {'sense': ab(d['sense_R12']), 'cs': ab(cs_strong)}
fig = plt.figure(figsize=(10.24, 6.8))
for j, (key, nm, col, clues) in enumerate([
        ('sense', 'PI pushed too far', PI,
         ['Grainy noise, worst where coils overlap least',
          'Often worst deep in the centre, far from coils',
          'Residual fold-over ghosts at fixed spacing',
          'Edges stay sharp under the noise']),
        ('cs', 'CS pushed too far', CS,
         ['Image looks clean, even "too clean"',
          'Waxy, plastic texture in flat tissue',
          'Soft edges; small, faint lesions fade',
          'Streaks may show on 3D reformats [15]'])]):
    ax = fig.add_axes([0.02 + j*0.5, 0.36, 0.22, 0.5]); img(ax, atlas[key], None, VM)
    ax2 = fig.add_axes([0.255 + j*0.5, 0.36, 0.22, 0.5]); img(ax2, atlas[key][LC], None, VM)
    fig.text(0.25 + j*0.5, 0.88, f'{nm}\n' + (f'R = {netR[12]:.0f}, strong denoising' if key == 'cs' else f'R = {netR[12]:.0f}'), ha='center', color=col, fontsize=16, fontweight='bold')
    for i, c in enumerate(clues):
        fig.text(0.03 + j*0.5, 0.29 - i*0.065, '•  ' + c, color=FG, fontsize=12.5)
fig.add_artist(plt.Line2D([0.5, 0.5], [0.05, 0.93], color='#333333', lw=1.5))
finish(fig, OUT + 'Fig23_artefact_atlas.png', None)

# ---------- Fig 24: PI vs CS at a glance ----------
rows = [('', 'Parallel imaging', 'Compressed sensing'),
        ('Fills the gaps using', 'Coil sensitivity maps', 'Image sparsity (a prior)'),
        ('Skips k-space', 'Regularly', 'Pseudo-randomly, dense centre'),
        ('Aliasing before recon', 'Sharp fold-over copies', 'Diffuse, noise-like haze'),
        ('Fails with', 'Noise (g-factor), residual folds', 'Blur, waxy texture, lost detail'),
        ('Limited by', 'Number and layout of coils', 'Sparsity of the anatomy, recon time'),
        ('Reconstruction', 'Fast, direct', 'Iterative, slower'),
        ('Gains most in', 'Most sequences, 2D and 3D', '3D and dynamic imaging'),
        ('Tuning knob', 'Acceleration factor', 'Acceleration factor + denoising level')]
fig, ax = blank((10.24, 6.6))
for i, r in enumerate(rows):
    y = 0.88 - i*0.095
    if i: ax.add_patch(plt.Rectangle((0.03, y - 0.045), 0.94, 0.09, color='#111111' if i % 2 else BG, transform=ax.transAxes))
    for x, t, c in [(0.04, r[0], MUTED), (0.31, r[1], PI), (0.65, r[2], CS)]:
        ax.text(x, y, t, color=c if i == 0 or x == 0.04 else FG, fontsize=14 if i == 0 else 12.5,
                fontweight='bold' if i == 0 or x == 0.04 else 'normal', va='center', transform=ax.transAxes)
ax.text(0.5, 0.965, 'PI versus CS at a glance', ha='center', fontsize=17, fontweight='bold', transform=ax.transAxes)
finish(fig, OUT + 'Fig24_pi_vs_cs_table.png', None, 'Synthesis of references 1-11 and 15.')

# ---------- Fig 25: hybrid reconstruction and timeline ----------
fig, ax = blank((10.24, 6.6))
ax.text(0.5, 0.955, 'Clinical products solve one equation with several helpers', ha='center', fontsize=17, fontweight='bold', transform=ax.transAxes)
box(ax, 0.03, 0.62, 0.18, 0.16, 'Measured\nk-space', FG, 13)
helpers = [('Data consistency\n(match measured data)', FG), ('Coil sensitivities\n(parallel imaging)', PI),
           ('Sparsity prior\n(compressed sensing)', CS), ('Learned prior\n(deep learning)', L1)]
for i, (t, c) in enumerate(helpers):
    box(ax, 0.28 + (i % 2)*0.235, 0.73 - (i // 2)*0.17, 0.21, 0.14, t, c, 11)
box(ax, 0.8, 0.62, 0.17, 0.16, 'Image', FG, 13)
arrow(ax, 0.215, 0.7, 0.29, 0.7); arrow(ax, 0.73, 0.7, 0.795, 0.7)
ax.plot([0.05, 0.95], [0.3, 0.3], color=MUTED, lw=2, transform=ax.transAxes)
events = [(1999, 'SENSE [1]', PI), (2002, 'GRAPPA [2]', GR), (2006, 'CS theory [4,5]', CS),
          (2007, 'Sparse MRI [6]', CS), (2017, 'CS products\ncleared by FDA [19]', CS), (2018, 'Learned recon [16]', L1)]
for i, (yr, t, c) in enumerate(events):
    x = 0.05 + (yr - 1997) / (2020 - 1997) * 0.9
    ax.plot([x], [0.3], 'o', color=c, ms=11, transform=ax.transAxes)
    up = i % 2 == 0
    ax.text(x, 0.36 if up else 0.13, f'{yr}\n{t}', ha='center', va='bottom' if up else 'bottom', color=FG, fontsize=11.5, transform=ax.transAxes)
finish(fig, OUT + 'Fig25_hybrid_timeline.png', None, 'Sources: references 1, 2, 4-6, 16 and 19.')

# ---------- Fig 26: where CS earns its keep ----------
apps = [('3D brain (FLAIR, MPRAGE)', 3, '[8,10]'), ('3D MRCP in one breath-hold', 3, '[12]'),
        ('Isotropic 3D knee', 3, '[13,14,18]'), ('Dynamic and cardiac cine', 3, '[9,10]'),
        ('3D T1 body, contrast-enhanced', 2, '[9]'), ('2D turbo spin echo', 1, '[8]'), ('EPI and diffusion', 1, '[10]')]
fig, ax = blank((10.24, 6.4))
ax.text(0.5, 0.955, 'Where CS earns its keep', ha='center', fontsize=17, fontweight='bold', transform=ax.transAxes)
ax.text(0.62, 0.865, 'Benefit', color=MUTED, fontsize=12, transform=ax.transAxes)
for i, (t, n, ref) in enumerate(apps):
    y = 0.79 - i*0.1
    ax.text(0.05, y, t, color=FG, fontsize=13.5, va='center', transform=ax.transAxes)
    for k in range(3):
        ax.plot([0.62 + k*0.05], [y], 'o', ms=17, color=CS if k < n else '#2A2A2A', transform=ax.transAxes)
ax.text(0.05, 0.07, 'Gain is largest where many phase-encoding steps are acquired (3D, dynamic) and smallest in 2D TSE and EPI.',
        color=FG, fontsize=11.5, transform=ax.transAxes)
finish(fig, OUT + 'Fig26_applications.png', None, 'Qualitative summary of references 8-15 and 18.')

# ---------- Fig 27: practical pathway ----------
steps = ['Name the question and the smallest lesion that must not be missed',
         'Start from the vendor default CS factor and a medium denoising level',
         'Scan a phantom and volunteers at stepped factors, all else fixed',
         'Compare with the reference lesion by lesion; read the reformats',
         'Adopt the highest factor that loses nothing, then step back one level']
flags = ['Waxy or plastic texture', 'Small or faint lesions missing', 'Streaks on reformats',
         'Denoising raised to hide noise']
fig, ax = blank((10.24, 7.0))
ax.text(0.5, 0.955, 'Choosing and validating CS settings', ha='center', fontsize=17, fontweight='bold', transform=ax.transAxes)
for i, s in enumerate(steps):
    y = 0.8 - i*0.15
    box(ax, 0.06, y - 0.055, 0.6, 0.11, s, CS, 11)
    ax.text(0.03, y, str(i + 1), color=CS, fontsize=15, fontweight='bold', va='center', ha='center', transform=ax.transAxes)
    if i < 4: arrow(ax, 0.36, y - 0.06, 0.36, y - 0.09)
ax.text(0.69, 0.82, 'Red flags', color=PI, fontsize=15, fontweight='bold', transform=ax.transAxes)
for i, f in enumerate(flags):
    ax.text(0.69, 0.74 - i*0.08, '•  ' + f, color=FG, fontsize=12.5, transform=ax.transAxes)
finish(fig, OUT + 'Fig27_pathway.png', None, 'Original work for this exhibit.')

# ---------- Fig 28: take-home messages ----------
msgs = ['Every fast scan skips k-space; methods differ in how they fill the gaps.',
        'PI uses coils and fails with noise. CS uses sparsity and fails with blur.',
        'Random sampling turns fold-over into haze that the reconstruction can remove.',
        'Much of the clean CS look is denoising: check the denoising level too.',
        'Small, faint lesions go first. With CS the loss is quiet. Validate per lesion.']
fig, ax = blank((10.24, 6.4))
ax.text(0.5, 0.93, 'Take-home messages', ha='center', fontsize=19, fontweight='bold', transform=ax.transAxes)
for i, m in enumerate(msgs):
    y = 0.77 - i*0.15
    ax.text(0.06, y, str(i + 1), color=CS, fontsize=24, fontweight='bold', va='center', transform=ax.transAxes)
    ax.text(0.12, y, m, color=FG, fontsize=14, va='center', transform=ax.transAxes)
finish(fig, OUT + 'Fig28_take_home.png', None, 'Original work for this exhibit.')
print('diagrams done')
