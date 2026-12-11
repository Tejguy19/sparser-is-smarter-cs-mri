"""Acquisition and reconstruction for the EPOS simulation (v4).

Methods (all share the same coil maps, noise and number of acquired samples):
- SENSE: Tikhonov-regularised CG-SENSE on a regular lattice plus a calibration block.
- GRAPPA: k-space kernel fitted on the calibration block, then RSS-free coil combination.
- L1-SENSE (regular): the CS prior on the regular lattice (separates denoising from incoherence).
- CS: L1-wavelet + coil maps on a variable-density random mask (FISTA).
"""
import numpy as np, pywt
from phantom import N, M

def F(x):
    return np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(x, axes=(-2, -1)), norm='ortho'), axes=(-2, -1))
def Fh(k):
    return np.fft.fftshift(np.fft.ifft2(np.fft.ifftshift(k, axes=(-2, -1)), norm='ortho'), axes=(-2, -1))

def crop_k(kf):
    """Keep the central N x N of fine-grid k-space and rescale so image
    intensities match the fine grid."""
    c = M//2; h = N//2
    return kf[..., c-h:c+h, c-h:c+h] * (N / M)

def acs_block(size):
    a = np.zeros((N, N), bool); h = size//2
    a[N//2-h:N//2+h, N//2-h:N//2+h] = True
    return a

def regular_mask(Ry, Rx, acs=32):
    m = np.zeros((N, N), bool); m[::Ry, ::Rx] = True
    return m | acs_block(acs) if acs else m

def vd_mask(n_samples, acs=32, power=3.0, seed=0):
    """Variable-density random mask with a fully sampled centre and exactly
    n_samples points."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:N, :N] - N/2
    r = np.sqrt(yy**2 + xx**2) / (N/np.sqrt(2))
    w = np.clip(1 - r, 1e-6, None)**power
    c = acs_block(acs)
    m = c.copy()
    need = n_samples - c.sum()
    cand = np.flatnonzero(~c.ravel())
    p = w.ravel()[cand]; p = p / p.sum()
    pick = rng.choice(cand, size=need, replace=False, p=p)
    m.ravel()[pick] = True
    return m

def acquire(kfull_clean, mask, sigma, seed=1):
    rng = np.random.default_rng(seed)
    noise = sigma*(rng.standard_normal(kfull_clean.shape) + 1j*rng.standard_normal(kfull_clean.shape))/np.sqrt(2)
    return (kfull_clean + noise) * mask

def coil_combine(imgs, S):
    return (np.conj(S)*imgs).sum(0) / np.maximum((np.abs(S)**2).sum(0), 1e-8)

# ---------- SENSE ----------
def _EhE(x, S, mask):
    return (np.conj(S)*Fh(mask*F(S*x))).sum(0)

def cg_sense(k, S, mask, mu=0.0, iters=40):
    b = (np.conj(S)*Fh(k)).sum(0)
    x = np.zeros((N, N), complex); r = b.copy(); p = r.copy(); rs = np.vdot(r, r).real
    for _ in range(iters):
        Ap = _EhE(p, S, mask) + mu*p
        a = rs / np.vdot(p, Ap).real
        x += a*p; r -= a*Ap
        rn = np.vdot(r, r).real
        if rn < 1e-12*np.vdot(b, b).real: break
        p = r + (rn/rs)*p; rs = rn
    return x

def g_factor(S, Ry, Rx):
    """Analytic SENSE g-factor (Pruessmann 1999) for a pure Ry x Rx lattice."""
    g = np.zeros((N, N)); dy, dx = N//Ry, N//Rx
    for y in range(dy):
        for x in range(dx):
            ys = [(y + i*dy) % N for i in range(Ry) for j in range(Rx)]
            xs = [(x + j*dx) % N for i in range(Ry) for j in range(Rx)]
            Sm = S[:, ys, xs]; A = Sm.conj().T @ Sm
            inside = np.abs(np.diag(A)) > 1e-10      # pixels outside the support are not unknowns
            if not inside.any():
                continue
            Ai = A[np.ix_(inside, inside)]
            gi = np.sqrt(np.abs(np.diag(np.linalg.inv(Ai))*np.diag(Ai)))
            g[np.array(ys)[inside], np.array(xs)[inside]] = gi
    return g

# ---------- GRAPPA ----------
def grappa(k, Ry, Rx, acs=32, lam=1e-3):
    """2D GRAPPA for a Ry x Rx lattice. Kernel: 4 x 4 lattice neighbours
    (3 along a fully sampled axis) from all coils, one kernel per missing offset,
    fitted on the calibration block by regularised least squares."""
    nc = k.shape[0]
    iy = [-1, 0, 1, 2] if Ry > 1 else [-1, 0, 1]
    ix = [-1, 0, 1, 2] if Rx > 1 else [-1, 0, 1]
    a = acs_block(acs); ys, xs = np.where(a)
    y0, y1, x0, x1 = ys.min(), ys.max()+1, xs.min(), xs.max()+1
    cal = k[:, y0:y1, x0:x1]
    out = k.copy()
    lat = np.zeros((N, N), bool); lat[::Ry, ::Rx] = True
    for dy in range(Ry):
        for dx in range(Rx):
            if dy == 0 and dx == 0:
                continue
            # training: every calibration position treated as a target
            src, tgt = [], []
            for ty in range(y0 + Ry, y1 - 2*Ry):
                for tx in range(x0 + Rx, x1 - 2*Rx):
                    by, bx = ty - dy, tx - dx
                    pts = [(by + i*Ry, bx + j*Rx) for i in iy for j in ix]
                    if all(y0 <= p < y1 and x0 <= q < x1 for p, q in pts):
                        src.append(np.concatenate([k[:, p, q] for p, q in pts]))
                        tgt.append(k[:, ty, tx])
            A = np.array(src); B = np.array(tgt)
            AhA = A.conj().T @ A
            W = np.linalg.solve(AhA + lam*np.trace(AhA).real/AhA.shape[0]*np.eye(AhA.shape[0]), A.conj().T @ B)
            # apply to every target with this offset
            Ty, Tx = np.mgrid[dy:N:Ry, dx:N:Rx]
            feats = []
            for i in iy:
                for j in ix:
                    py = (Ty - dy + i*Ry) % N; px = (Tx - dx + j*Rx) % N
                    feats.append(k[:, py, px])          # nc x ty x tx
            Fm = np.stack(feats, 0).transpose(2, 3, 0, 1).reshape(Ty.size, -1)  # order: (point, coil)
            Fm = np.stack(feats, 0)                      # P x nc x ...
            Fm = Fm.transpose(2, 3, 0, 1).reshape(Ty.size, len(feats)*nc)
            est = (Fm @ W).T.reshape(nc, *Ty.shape)
            fill = ~a[Ty, Tx]                            # keep measured calibration data
            o = out[:, Ty, Tx]; o[:, fill] = est[:, fill]; out[:, Ty, Tx] = o
    return out

# ---------- CS ----------
WAV, LEV = 'db4', 4
def _wt(x):
    arr, sl = pywt.coeffs_to_array(pywt.wavedec2(x, WAV, mode='periodization', level=LEV)); return arr, sl
def _iwt(arr, sl):
    return pywt.waverec2(pywt.array_to_coeffs(arr, sl, output_format='wavedec2'), WAV, mode='periodization')
def _soft(z, t):
    m = np.abs(z); return z*np.maximum(m - t, 0)/np.maximum(m, 1e-12)
def _prox(x, t, rng):
    approx = N // 2**LEV
    sy, sx = rng.integers(0, 16, 2)          # random shifts (cycle spinning)
    xs = np.roll(x, (sy, sx), (0, 1))
    ar, sl = _wt(xs.real); ai, _ = _wt(xs.imag); z = ar + 1j*ai
    a0 = z[:approx, :approx].copy(); z = _soft(z, t); z[:approx, :approx] = a0
    return np.roll(_iwt(z.real, sl) + 1j*_iwt(z.imag, sl), (-sy, -sx), (0, 1))

def cs_recon(k, S, mask, lam, iters=100, record=None, seed=0):
    rng = np.random.default_rng(seed)
    support = np.abs(S).sum(0) > 0          # object support from the coil maps (as SENSE uses)
    x = coil_combine(Fh(k), S); z = x.copy(); t = 1.0; hist = []
    for it in range(iters):
        grad = (np.conj(S)*Fh(mask*F(S*z) - k)).sum(0)
        xn = _prox(z - grad, lam, rng) * support
        tn = (1 + np.sqrt(1 + 4*t*t))/2
        z = xn + (t - 1)/tn*(xn - x); x, t = xn, tn
        if record is not None and (it + 1) in record: hist.append(x.copy())
    return x, hist

# ---------- metrics ----------
from skimage.metrics import structural_similarity as _ssim
def metrics(img, ref, head):
    a, r = np.abs(img), np.abs(ref)
    nrmse = np.linalg.norm((a - r)[head])/np.linalg.norm(r[head])
    return float(nrmse), float(_ssim(a*head, r*head, data_range=float(r.max())))
