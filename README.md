# DAS Diffusion Denoising

Self-supervised, CWT-conditioned diffusion denoising for Distributed Acoustic
Sensing (DAS) data — no labelled clean data required.

## Problem

Distributed Acoustic Sensing turns a fibre-optic cable into thousands of
virtual seismic sensors by sending laser pulses down the cable and measuring
backscatter. The catch is a very low signal-to-noise ratio: the useful seismic
signal is buried in strong, structured noise. Supervised denoising needs
clean reference data, which field DAS surveys rarely have, and classical
filters struggle to separate signal from coherent noise.

## Method

A DDPM-style conditional diffusion model, following Saad & Alkhalifah
(Geophysical Prospecting, 2026):

- The noisy DAS patch is transformed with a Continuous Wavelet Transform
  (CWT); the coarsest CWT scale acts as guidance/conditioning.
- Because conditioning comes from the noisy input itself, training is
  **self-supervised** — no clean labels are needed.
- The model predicts the clean input directly (x0 prediction), so inference
  takes one forward pass instead of hundreds of reverse-diffusion steps.
- A log-cosh loss makes training robust to amplitude spikes.
- An FK (frequency–wavenumber) dip filter is applied as a post-processing
  step.

## Datasets / notebooks

One notebook per field dataset (outputs stripped for a clean repo):

| Notebook | Dataset |
|---|---|
| `notebooks/Diffusion_DAS_Denoising_FORGE.ipynb` | FORGE geothermal site |
| `notebooks/Diffusion_DAS_Denoising_FORGE_PythonCWT.ipynb` | FORGE, Python CWT variant |
| `notebooks/Diffusion_DAS_Denoising_Greece.ipynb` | Southwest Greece / Methoni |
| `notebooks/Diffusion_DAS_Denoising_SAFOD.ipynb` | SAFOD (San Andreas Fault Observatory at Depth) |

## Status — read before running

This repo is a cleanup of the original B.Tech project submission, in
progress. Honest limitations of the current state:

- Field data (`.mat` files) and trained checkpoints (`.pt`) are **not** in
  this repo; notebooks expect them under `data/` and `checkpoints/`.
- Notebooks import a local `Utils` package (`Utils.utils`, `Utils.cmap`,
  `Utils.fk`, `Utils.CompactDiff_5`, and `Utils.bp` in the Python-CWT
  notebook) that is not yet included, so they still do not run standalone.
- The code that was copy-pasted identically into all four notebooks now
  lives in `src/das_diffusion/` (`GaussianDiffusion`, linear/cosine beta
  schedules, `LogCoshLoss`, `patchify`, `lr_schedule`), with tests in
  `tests/test_shared_modules.py`. The model definition
  (`Utils.CompactDiff_5`), FK filter, colormaps and data loading still
  need the original `Utils` package.
- Project report/presentation PDFs are not committed (TODO: add a link).

## How to run (once data + Utils are in place)

```bash
python -m venv .venv
# activate the venv, then:
pip install -r requirements.txt
jupyter notebook notebooks/
```

Place the dataset `.mat` files in `data/` and any pretrained weights in
`checkpoints/` (both gitignored).

## Authors

- Ishit Kalra
- Nitin Nigam

Supervisor: Prof. Simanchal Padhy, MFSDSAI, IIT Roorkee.

Based on: Saad & Alkhalifah, self-supervised conditional diffusion for DAS
denoising, *Geophysical Prospecting* (2026).

## License

MIT — see `LICENSE`.
