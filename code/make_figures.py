"""Builds the simulation figures (dark style) from results/recons.npz plus a few
extra reconstructions. Output: ../figures/*.png"""
import numpy as np, json, pywt
import matplotlib.pyplot as plt
from style import *
from phantom import make_object, coil_maps_recon, N
from recon import *

OUT = '../figures/'
d = np.load('results/recons.npz'); B = json.load(open('results/benchmark.json'))
truth, head = d['truth'], d['head'].astype(bool)
VM = float(np.abs(truth).max())*0.95
Rs = [2, 4, 6, 8, 12]
netR = {R: B['R'][str(R)]['net_R'] for R in Rs}
LC = (slice(152, 196), slice(128, 182))     # low-contrast insert
BARS = (slice(18, 56), slice(98, 140))      # line pairs
ab = np.abs

# ---------- Fig 2: k-space primer ----------
k = F(truth); yy, xx = np.mgrid[:N, :N] - N/2; r = np.hypot(yy, xx)
cen = r < 12
fig, ax = plt.subplots(1, 4, figsize=(10.24, 3.6))
img(ax[0], ab(truth), 'Image', VM)
ax[1].imshow(np.log1p(ab(k)*50), cmap='gray'); ax[1].set_axis_off(); ax[1].set_title('k-space', fontsize=12, fontweight='bold')
img(ax[2], ab(Fh(k*cen)), 'Centre only: contrast', VM)
img(ax[3], ab(Fh(k*~cen))*3, 'Edges only: detail', VM)
fig.subplots_adjust(left=0.01, right=0.99, top=0.78, bottom=0.06, wspace=0.04)
finish(fig, OUT+'Fig02_kspace_primer.png', 'The centre of k-space holds contrast; the edges hold detail')

# ---------- Fig 3: sparsity ----------
c, sl = pywt.coeffs_to_array(pywt.wavedec2(ab(truth), 'db4', mode='periodization', level=4))
thr = np.quantile(ab(c), 0.95); c5 = c*(ab(c) >= thr)
w5 = pywt.waverec2(pywt.array_to_coeffs(c5, sl, output_format='wavedec2'), 'db4', mode='periodization')
p5 = ab(truth)*(ab(truth) >= np.quantile(ab(truth), 0.95))
fig, ax = plt.subplots(1, 4, figsize=(10.24, 3.6))
img(ax[0], ab(truth), 'Original', VM)
ax[1].imshow(np.log1p(ab(c)*20), cmap='gray'); ax[1].set_axis_off(); ax[1].set_title('Wavelet coefficients', fontsize=12, fontweight='bold')
img(ax[2], w5, 'Keep largest 5% wavelets', VM, color=CS)
img(ax[3], p5, 'Keep brightest 5% pixels', VM, color=PI)
fig.subplots_adjust(left=0.01, right=0.99, top=0.78, bottom=0.06, wspace=0.04)
finish(fig, OUT+'Fig03_sparsity.png', 'Images are compressible: 5% of wavelet coefficients keep the picture')

# ---------- Fig 4: regular vs random sampling ----------
S = coil_maps_recon()
mr = regular_mask(4, 1, acs=0).astype(float); mv = vd_mask(int(mr.sum()), acs=16, seed=3).astype(float)
from scipy.ndimage import maximum_filter
psf = lambda m: maximum_filter(ab(Fh(m)), size=5)     # peaks widened so they are visible at poster size
fig, ax = plt.subplots(2, 3, figsize=(10.24, 7.0))
for i, (m, name, col) in enumerate([(mr, 'Regular (parallel imaging)', PI), (mv, 'Variable-density random (CS)', CS)]):
    img(ax[i, 0], m, f'{name}\nsampling, R = 4', 1, color=col, crop=False)
    p = psf(m); img(ax[i, 1], np.log1p(p/p.max()*200), 'Point-spread function', None, color=col, crop=False)
    z = ab(Fh(F(truth)*m)); img(ax[i, 2], z, 'Zero-filled image', np.percentile(z, 99.5), color=col, crop=False)
ax[0, 2].text(0.5, -0.08, 'Coherent fold-over copies', transform=ax[0, 2].transAxes, ha='center', color=PI, fontsize=11)
ax[1, 2].text(0.5, -0.08, 'Noise-like haze, no copies', transform=ax[1, 2].transAxes, ha='center', color=CS, fontsize=11)
fig.subplots_adjust(left=0.01, right=0.99, top=0.88, bottom=0.07, wspace=0.04, hspace=0.25)
finish(fig, OUT+'Fig04_sampling_psf.png', 'Regular skipping folds the image; random skipping spreads the error as haze')

# ---------- Fig 5: CS iterations ----------
xf, Sf, _ = make_object(); kc = crop_k(F(Sf*xf))
m8 = d['mask_vd_R8']; k8 = acquire(kc, m8, B['sigma'], seed=18)
rec = [1, 3, 10, 30, 100]; _, hist = cs_recon(k8, S, m8, B['R']['8']['cs']['lam'], 100, record=rec)
fig, ax = plt.subplots(2, 5, figsize=(10.24, 4.9))
for j, (it, h) in enumerate(zip(rec, hist)):
    img(ax[0, j], ab(h), f'Iteration {it}', VM, color=CS)
    img(ax[1, j], ab(ab(h) - ab(truth))*5, None, VM, cmap=ERR)
ax[1, 0].set_ylabel('Error x5', color=FG)
fig.subplots_adjust(left=0.01, right=0.99, top=0.84, bottom=0.06, wspace=0.03, hspace=0.06)
finish(fig, OUT+'Fig05_cs_iterations.png', f'CS reconstruction at R = {netR[8]:.1f}: the haze clears first, edges converge last')

# ---------- Fig 7: matched comparison grid ----------
cols = [2, 4, 8, 12]
fig, ax = plt.subplots(3, 5, figsize=(10.24, 6.6))
img(ax[0, 0], ab(truth), 'Reference', VM)
for i in (1, 2): ax[i, 0].set_axis_off()
for j, R in enumerate(cols, 1):
    for i, (key, name, col) in enumerate([('sense', 'SENSE', PI), ('grappa', 'GRAPPA', GR), ('cs', 'CS', CS)]):
        img(ax[i, j], ab(d[f'{key}_R{R}']), f'{name}  R = {netR[R]:.1f}' , VM, color=col)
fig.subplots_adjust(left=0.01, right=0.99, top=0.88, bottom=0.05, wspace=0.03, hspace=0.18)
finish(fig, OUT+'Fig07_matched_grid.png', 'Same object, coils, noise and number of samples: SENSE, GRAPPA and CS')

# ---------- Fig 9: two failure signatures at R = 8 ----------
R = 8
fig, ax = plt.subplots(2, 3, figsize=(10.24, 7.0))
img(ax[0, 0], ab(d['sense_R8']), 'SENSE', VM, color=PI)
img(ax[0, 1], ab(ab(d['sense_R8']) - ab(truth))*5, 'SENSE error x5', VM, cmap=ERR, color=PI)
g = d['g_R8']; im = ax[0, 2].imshow(np.where(head, g, np.nan)[HEADCROP], cmap='inferno', vmin=1, vmax=3); ax[0, 2].set_axis_off(); ax[0, 2].set_title('g-factor map (1 to 3)', color=PI, fontsize=12, fontweight='bold')
img(ax[1, 0], ab(d['cs_R8']), 'CS', VM, color=CS)
img(ax[1, 1], ab(ab(d['cs_R8']) - ab(truth))*5, 'CS error x5', VM, cmap=ERR, color=CS)
img(ax[1, 2], ab(d['l1reg_R8']), 'Sparsity prior, regular mask', VM, color=L1)
fig.subplots_adjust(left=0.01, right=0.99, top=0.88, bottom=0.05, wspace=0.03, hspace=0.12)
finish(fig, OUT+'Fig09_failure_signatures.png', f'At R = {netR[8]:.1f}: PI fails with noise where g is high; CS fails at edges and fine detail')

# ---------- Fig 10: curves ----------
fig, ax = plt.subplots(1, 2, figsize=(10.24, 4.6))
for key, name, col, ls in [('sense', 'SENSE', PI, '-'), ('grappa', 'GRAPPA', GR, '--'), ('l1_regular', 'Sparsity prior, regular mask', L1, ':'), ('cs', 'CS (random mask)', CS, '-')]:
    x = [netR[R] for R in Rs]
    ax[0].plot(x, [100*B['R'][str(R)][key]['nrmse'] for R in Rs], ls, color=col, lw=2.5, marker='o', label=name)
    ax[1].plot(x, [B['R'][str(R)][key]['ssim'] for R in Rs], ls, color=col, lw=2.5, marker='o', label=name)
ax[0].set_ylabel('Error, NRMSE (%)'); ax[1].set_ylabel('Structural similarity (SSIM)')
for a in ax:
    a.set_xlabel('Net acceleration factor'); a.grid(color='#333333'); a.spines[['top', 'right']].set_visible(False)
ax[0].legend(loc='upper left', fontsize=10)
fig.subplots_adjust(left=0.08, right=0.98, top=0.86, bottom=0.14, wspace=0.28)
finish(fig, OUT+'Fig10_error_curves.png', 'Error grows with acceleration for every method; CS grows slowest')

# ---------- Fig 11: the denoising dial ----------
lam_best = B['R']['8']['cs']['lam']
lams = [lam_best/5, lam_best, lam_best*8, lam_best*60]
names = ['Too low: haze', 'Lowest error', 'Higher', 'Too high: waxy']
fig, ax = plt.subplots(2, 4, figsize=(10.24, 5.6))
for j, (l, nm) in enumerate(zip(lams, names)):
    x, _ = cs_recon(k8, S, m8, l, 100)
    img(ax[0, j], ab(x), f'{nm}\nlambda = {l:.2g}', VM, color=CS)
    img(ax[1, j], ab(x)[LC], None, VM)
fig.subplots_adjust(left=0.01, right=0.99, top=0.86, bottom=0.06, wspace=0.03, hspace=0.08)
finish(fig, OUT+'Fig11_denoising_dial.png', f'The hidden dial at R = {netR[8]:.1f}: more smoothing looks cleaner, erases faint discs')

# ---------- Fig 12: the vanishing lesion ----------
fig, ax = plt.subplots(2, 5, figsize=(10.24, 4.8))
img(ax[0, 0], ab(truth)[LC], 'Reference', VM); ax[1, 0].set_axis_off()
for j, R in enumerate([4, 8, 12], 1):
    img(ax[0, j], ab(d[f'sense_R{R}'])[LC], f'SENSE R = {netR[R]:.1f}', VM, color=PI)
    img(ax[1, j], ab(d[f'cs_R{R}'])[LC], f'CS R = {netR[R]:.1f}', VM, color=CS)
img(ax[0, 4], ab(truth)[BARS], 'Line pairs: reference', VM); img(ax[1, 4], ab(d['cs_R12'])[BARS], f'CS R = {netR[12]:.1f}', VM, color=CS)
fig.subplots_adjust(left=0.01, right=0.99, top=0.84, bottom=0.06, wspace=0.05, hspace=0.2)
finish(fig, OUT+'Fig12_vanishing_lesion.png', 'Faint, small discs fade first: hidden by noise with SENSE, softened with CS')
print('done')
