# Front-aware PINNs for CO2--brine displacement fronts

Repository: <https://github.com/ZhaiHenglai/front-aware-pinn-co2-brine>

This repository contains the manuscript-specific H/K training and evaluation source, figure-generation source, 20 sanitized K run configurations, portable Slurm templates, tests, environment information and external-asset metadata for the associated article on front-aware physics-informed neural networks for CO2--brine displacement fronts. It excludes all large tensors, checkpoints and native IC-FERST output. Processed and figure-source datasets are deposited in the linked Zenodo records.

## Verification boundary

Run `PYTHONDONTWRITEBYTECODE=1 python3 tools/smoke_code_only.py` for the no-large-assets smoke check. The code-only checks validate source integrity, configuration structure, syntax, imports and tests that do not require large assets. They do not retrain the models, reevaluate checkpoints or rerun IC-FERST. The public Zenodo records containing the external assets are listed in `ZENODO_RECORDS.md`; each deposit includes its own manifest and SHA-256 checksums.

## Licensing and release status

See `LICENSE.md`, `THIRD_PARTY_NOTICES.md`, `RELEASE_STATUS.md` and `ZENODO_RECORDS.md` for the licence scope, third-party notices, release state and external research objects.

## Revision R1 (version 2.0.0)

The revision code is in `code/R1` (see `code/R1/README_R1.md`) with case definitions in `configurations/R1`. A minimal example recomputes the principal H comparison from released checkpoints and evaluation references:

```
python examples/reproduce_H_N2_vs_N4.py --ref21 <ref21_H> --ckpt-root <checkpoint folder> --out <out> --device cpu
```

Expected: held-out front-band RMSE 0.0343 (N2) and 0.0361 (N4); N4 - N2 = +0.0018, higher in 8 of 8 seeds. Training a role uses `code/R1/pinn_gse_r1.py` with a run configuration (`PINN_R1_CONFIG`); `code/R1/slurm` has launchers.
