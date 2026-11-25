# Changelog

## 2.0.0

- Adds the code of the revision (R1) of the associated article: `code/R1` (trainer, roles N0–N7, revised injection-flux
  convention, CoolProp-based CO2 equation of state, pressure treatment, local FV options, hold-out partitions, evaluator v2.1,
  one-dimensional benchmark, campaign definitions, tests), `configurations/R1` (cases H, K0, K1, K2, HQ2, HPC and the sealed
  EOS record) and `examples/reproduce_H_N2_vs_N4.py` (minimal example reproducing the paired H comparison of N2 and N4).
- The H/K code of version 1.0.x is unchanged. Revision data, checkpoints and evaluation outputs are in version 2.0.0 of
  the Zenodo records listed in `ZENODO_RECORDS.md`.

## 1.0.1

- Replaced release-candidate wording with the verified public release state.
- Added persistent links for the five published Zenodo research objects.
- No scientific code, configuration or numerical content changed.

## 1.0.0

- Initial manuscript-specific release of the H/K training, evaluation and figure-generation code.
- Includes 20 sanitized K run configurations, portable Slurm templates, tests and external-asset metadata.
- Excludes large research-data assets, checkpoints and native IC-FERST outputs, which are assigned to linked data records.
