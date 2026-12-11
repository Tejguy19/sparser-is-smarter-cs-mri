"""Phantom and coil model for the EPOS simulation (v4).

Changes from v3:
- Grid N = 240 (divisible by 2, 3, 4 and 8), so regular undersampling folds onto
  whole pixels. In v3, N = 256 with R = 3 along one axis made the SENSE unfolding
  inexact and exaggerated PI failure at R = 6 and 12.
- The object is drawn on a 2x finer grid (480) and only the central 240 x 240 of
  k-space is kept, so the data are not generated on the reconstruction grid
  (avoids the "inverse crime"), and a faint smooth texture is added so the
  object is less artificially sparse.
- Coil sensitivities are narrower (closer to a real 16-channel head array), which
  brings the g-factor into the range reported for clinical head coils.
"""
import numpy as np
from skimage.data import shepp_logan_phantom
from skimage.transform import resize
from skimage.draw import disk
from scipy.ndimage import gaussian_filter

N = 240          # reconstruction grid
UP = 2           # oversampling factor for the "true" object
M = N * UP

def _draw(n):
    s = n / 256.0                      # geometry was designed on a 256 grid
    p = shepp_logan_phantom()          # 400 x 400, Shepp & Logan 1974 (Toft's modified version)
    p = resize(p, (n, n), order=0, anti_aliasing=False, preserve_range=True)
    p = np.round(p, 3)
    yy, xx = np.mgrid[:n, :n]
    head = ((yy - n/2)/(n*0.46))**2 + ((xx - n/2)/(n*0.345))**2 <= 1.0
    out = np.zeros_like(p)
    m = {1.0: 0.95, 0.4: 0.85, 0.298: 0.72, 0.2: 0.55, 0.098: 0.42, 0.0: 0.18}
    for k, v in m.items():
        out[np.isclose(p, k, atol=0.02)] = v
    out[~head] = 0
    # faint smooth texture (about 2% of brain signal), fixed seed
    rng = np.random.default_rng(7)
    tex = gaussian_filter(rng.standard_normal((n, n)), 3*s)
    tex = tex / tex.std() * 0.02 * 0.55
    brain = (out > 0.3) & (out < 0.9)
    out = out + tex * brain
    # low-contrast disc insert: 4, 8, 15 % contrast; radii 1.5-5 px (at 256 scale)
    base = 0.55
    cy0, cx0 = 175*s, 148*s
    lc = []
    for r_i, c in enumerate([0.04, 0.08, 0.15]):
        for c_i, rad in enumerate([1.5, 2.5, 3.5, 5.0]):
            cy, cx = cy0 + r_i*12*s, cx0 + c_i*12*s
            rr, cc = disk((cy, cx), rad*s, shape=out.shape)
            out[rr, cc] = base*(1 + c)
            lc.append((cy/s, cx/s, rad, c))
    # line-pair insert: periods 2, 3, 4 px (at 256 scale)
    x0, y0 = int(113*s), int(27*s)
    for i, per in enumerate([2, 3, 4]):
        ys = int(y0 + i*8*s)
        for x in range(x0, x0 + int(30*s)):
            out[ys:ys + int(6*s), x] = 0.95 if ((x - x0)//max(1, int(per*s))) % 2 == 0 else 0.30
    return out, head

def coil_maps(n, nc=16, width=0.26):
    """Gaussian-falloff surface coils on an ellipse just outside the head,
    with a smooth phase. Normalised so the root-sum-of-squares peaks at 1."""
    yy, xx = (np.mgrid[:n, :n] - n/2) / n
    maps = []
    for c in range(nc):
        th = 2*np.pi*c/nc
        cy, cx = 0.52*np.sin(th), 0.40*np.cos(th)
        d2 = ((yy - cy)**2 + (xx - cx)**2) / width**2
        ph = np.exp(1j*(2.5*(yy*np.cos(th) + xx*np.sin(th)) + th))
        maps.append(np.exp(-d2) * ph)
    S = np.array(maps)
    return S / np.sqrt((np.abs(S)**2).sum(0)).max()

def make_object():
    """Returns the fine-grid object, fine-grid coil maps and the
    reconstruction-grid head mask."""
    xf, headf = _draw(M)
    Sf = coil_maps(M)
    _, head = _draw(N)
    return xf, Sf, head

def coil_maps_recon(head=None, margin=4):
    """Maps used by the reconstructions: the true maps restricted to a slightly
    dilated object support, as scanner calibration (ESPIRiT-style) does.
    Unmasked maps would make SENSE solve for empty background as well."""
    from scipy.ndimage import binary_dilation
    S = coil_maps(N)
    if head is None:
        _, head = _draw(N)
    return S * binary_dilation(head, iterations=margin)
