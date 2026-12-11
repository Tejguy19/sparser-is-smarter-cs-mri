# Sparser is smarter: compressed sensing vs SENSE and GRAPPA, in one open simulation

Companion code for the ECR 2027 educational exhibit (EPOS) **"Sparser is smarter: a practical introduction to compressed sensing in MRI"** by G. V. Sai Tejaswi and co-authors.

Radiologists read images labelled "CS 8" every day, but rarely see what was traded for the time saved. This repository rebuilds every simulation figure in the exhibit from scratch, so anyone can check the numbers, change a setting and watch what happens.

![Matched comparison](figures/Fig07_matched_grid.png)

## What the code teaches

| Figure | Idea |
|---|---|
| Fig 1 | Compressed sensing needs three ingredients: sparsity, incoherent sampling, iterative reconstruction |
| Fig 2 | The centre of k-space holds contrast; the periphery holds detail |
| Fig 3 | Images are compressible: 5% of wavelet coefficients keep the picture |
| Fig 4 | Regular skipping folds the image; random skipping turns the error into haze |
| Fig 5, 6 | The CS loop, iteration by iteration (Fig 6 is an animation) |
| Fig 7, 8 | SENSE, GRAPPA and CS on the same object, coils, noise and number of samples (Fig 8 is an animation) |
| Fig 9 | Two failure signatures: PI fails with noise that follows the g-factor map; CS fails at edges and fine detail |
| Fig 10 | Error (NRMSE) and structural similarity (SSIM) against acceleration |
| Fig 11 | The hidden dial: CS regularisation ("denoising") level |
| Fig 12 | Faint, small targets fade first |
| Fig 23 | Artefact atlas: how to tell which method was pushed too far |
| Figs 24 to 28 | Summary table, hybrid reconstruction and timeline, applications, validation pathway, take-home messages |

Figures 13 to 22 of the exhibit are scanner images and are not part of this repository.

## The simulation in one paragraph

A modified Shepp-Logan head phantom (Shepp and Logan, 1974) with a faint texture, a low-contrast disc insert (4%, 8% and 15% contrast) and three line-pair groups is drawn on a 480 x 480 grid. Sixteen smooth, complex coil maps are applied, and only the central 240 x 240 of k-space is kept, so the reconstruction never sees the grid the data were made on (this avoids the "inverse crime"). Complex Gaussian noise is added. At each acceleration every method gets **the same number of k-space samples** (a 32 x 32 calibration block plus the rest):

- **SENSE**: regular 2D undersampling, conjugate-gradient SENSE with optional Tikhonov regularisation, plus an analytic g-factor map.
- **GRAPPA**: same regular mask, 2D kernel fitted on the calibration block.
- **Sparsity prior, regular mask**: the CS reconstruction run on the regular PI mask. This separates how much of CS's gain comes from the sparsity prior and how much from random sampling.
- **CS**: variable-density random mask, L1-wavelet reconstruction (Daubechies-4, FISTA, 100 iterations, cycle spinning) using the same coil maps, as clinical CS-plus-PI products do (Lustig et al., 2007).

Each method's tuning weight is chosen from a grid by its lowest error against the truth, so **every method is shown at its best case**. Coil maps used for reconstruction are restricted to the object support, as scanner calibration does.

## Results (`code/results/benchmark.json`)

Full sampling with the same noise: NRMSE 1.5%, SSIM 0.982. Cells show NRMSE (%) / SSIM; g99 is the 99th-percentile g-factor of the SENSE lattice.

| Net R | g99 | SENSE | GRAPPA | Sparsity prior, regular | CS |
|---|---|---|---|---|---|
| 2.0 | 1.01 | 2.2 / 0.966 | 2.2 / 0.967 | 1.7 / 0.985 | 1.8 / 0.986 |
| 3.8 | 1.01 | 3.1 / 0.942 | 3.1 / 0.946 | 2.2 / 0.969 | 2.4 / 0.975 |
| 5.5 | 1.30 | 4.2 / 0.914 | 4.3 / 0.912 | 2.7 / 0.962 | 2.7 / 0.973 |
| 7.1 | 2.14 | 5.2 / 0.890 | 6.7 / 0.851 | 3.2 / 0.957 | 3.1 / 0.973 |
| 10.0 | 4.03 | 6.0 / 0.867 | 9.7 / 0.822 | 3.9 / 0.949 | 3.5 / 0.957 |

How to read it:

1. Error rises with acceleration for every method. CS rises slowest.
2. Most of the clean CS look comes from the sparsity prior, which also works on a regular mask. Random sampling adds its own gain mainly at high acceleration.
3. A piecewise-smooth phantom is unusually sparse, so these numbers illustrate the principle and favour CS. They do not predict clinical performance.
4. At net R 10 the best CS weight sits at the low end of the tuning grid, so a finer grid could lower CS error slightly. That would only widen the gap shown.

## Run it

```bash
pip install -r requirements.txt
cd code
python run_benchmark.py     # about 10 minutes on a laptop; writes results/
python make_figures.py      # Figs 2-5, 7, 9-12
python make_diagrams.py     # Figs 1, 6, 8, 23-28
```

Figures are written to `figures/` with a black background for the reading room. Change `SIGMA`, the acceleration lattices or the coil model (`coil_maps` in `phantom.py`) and rerun to explore.

## Files

- `code/phantom.py`: phantom and coil model
- `code/recon.py`: Fourier operators, masks, CG-SENSE, g-factor, GRAPPA, CS (FISTA), metrics
- `code/run_benchmark.py`: the matched head-to-head
- `code/make_figures.py`, `code/make_diagrams.py`, `code/style.py`: figures

## Key references

1. Pruessmann KP et al. SENSE: sensitivity encoding for fast MRI. Magn Reson Med. 1999;42:952-962.
2. Griswold MA et al. Generalized autocalibrating partially parallel acquisitions (GRAPPA). Magn Reson Med. 2002;47:1202-1210.
3. Lustig M, Donoho D, Pauly JM. Sparse MRI: the application of compressed sensing for rapid MR imaging. Magn Reson Med. 2007;58:1182-1195.
4. Beck A, Teboulle M. A fast iterative shrinkage-thresholding algorithm for linear inverse problems. SIAM J Imaging Sci. 2009;2:183-202.
5. Shepp LA, Logan BF. The Fourier reconstruction of a head section. IEEE Trans Nucl Sci. 1974;21:21-43.

## Licence

Code: MIT licence (see `LICENSE`). Figures in `figures/`: CC BY 4.0, credit "G. V. Sai Tejaswi, Sparser is smarter (ECR 2027)".

This repository contains simulated data only: no patient images, scanner data or personal information. The code was written with help from an AI assistant (Claude, Anthropic) and checked by the author.
