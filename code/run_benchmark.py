"""Matched head-to-head: SENSE, GRAPPA, L1-SENSE on the regular mask, and CS,
at R = 2 to 12. Every method gets the same object, coils, noise level and
number of acquired samples. Each method's tuning weight is chosen by grid
search against the truth ("best case" for every method, stated on the poster).
Writes results/benchmark.json and results/recons.npz."""
import numpy as np, json, os, time
from phantom import make_object, coil_maps_recon, N
from recon import *

SIGMA = 0.0055
FAC = {2: (2, 1), 4: (2, 2), 6: (3, 2), 8: (4, 2), 12: (4, 3)}
MU = [0, 3e-3, 1e-2, 3e-2, 1e-1]
LAM = [0.00025, 0.0005, 0.001, 0.002, 0.004, 0.008]
GLAM = [1e-3, 1e-2, 3e-2, 1e-1]

os.makedirs('results', exist_ok=True)
xf, Sf, head = make_object(); S = coil_maps_recon(head)
kc = crop_k(F(Sf*xf)); truth = coil_combine(Fh(kc), S)
full = coil_combine(Fh(acquire(kc, np.ones((N, N), bool), SIGMA)), S)
out = {'sigma': SIGMA, 'full': metrics(full, truth, head), 'R': {}}
store = {'truth': truth, 'full': full, 'head': head}
print('full', out['full'], flush=True)

def best(fn, grid):
    res = [(metrics(img, truth, head), p, img) for p in grid for img in [fn(p)]]
    return min(res, key=lambda r: r[0][0])

for R, (ry, rx) in FAC.items():
    t = time.time()
    m = regular_mask(ry, rx); n = int(m.sum())
    mv = vd_mask(n, seed=R)
    k = acquire(kc, m, SIGMA, seed=10+R); kv = acquire(kc, mv, SIGMA, seed=10+R)
    g = g_factor(S, ry, rx)
    sen = best(lambda mu: cg_sense(k, S, m, mu), MU)
    gra = best(lambda l: coil_combine(Fh(grappa(k, ry, rx, lam=l)), S), GLAM)
    l1r = best(lambda l: cs_recon(k, S, m, l)[0], LAM)
    cs = best(lambda l: cs_recon(kv, S, mv, l)[0], LAM)
    out['R'][R] = dict(lattice=[ry, rx], samples=n, samples_vd=int(mv.sum()), net_R=N*N/n,
                       g99=float(np.percentile(g[head], 99)), gmean=float(g[head].mean()),
                       sense=dict(nrmse=sen[0][0], ssim=sen[0][1], mu=sen[1]),
                       grappa=dict(nrmse=gra[0][0], ssim=gra[0][1], lam=gra[1]),
                       l1_regular=dict(nrmse=l1r[0][0], ssim=l1r[0][1], lam=l1r[1]),
                       cs=dict(nrmse=cs[0][0], ssim=cs[0][1], lam=cs[1]))
    for name, r in [('sense', sen), ('grappa', gra), ('l1reg', l1r), ('cs', cs)]:
        store[f'{name}_R{R}'] = r[2]
    store[f'g_R{R}'] = g; store[f'mask_reg_R{R}'] = m; store[f'mask_vd_R{R}'] = mv
    print(R, json.dumps(out['R'][R]), f'{time.time()-t:.0f}s', flush=True)

json.dump(out, open('results/benchmark.json', 'w'), indent=1)
np.savez_compressed('results/recons.npz', **store)
