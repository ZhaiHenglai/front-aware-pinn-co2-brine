# Release 2.0.0

Code of the revised manuscript (revision R1) of the associated article. Adds `code/R1` (trainer with the roles N0-N7, the
corrected injection-flux convention, the CoolProp-based CO2 equation of state, the revised pressure treatment, local
finite-volume options, hold-out partitions, evaluator v2.1, the one-dimensional benchmark, campaign definitions and tests),
`configurations/R1` (cases H, K0, K1, K2, HQ2 and HPC; sealed EOS record) and `examples/reproduce_H_N2_vs_N4.py`, which
recomputes the paired H comparison of N2 and N4 from the released checkpoints (N4 - N2 = +0.0018, 8 of 8 seeds). The H/K code
of releases 1.0.x, which accompanied the original submission, is unchanged. Data, checkpoints and evaluation outputs of the
revision are in version 2.0.0 of Zenodo Packages A-C (`ZENODO_RECORDS.md`); `R1_SOURCE_MANIFEST_SHA256.csv` lists the new files.

## 1.0.2

This metadata-only maintenance release replaces the remaining venue-specific
wording with a journal-neutral description of the associated article. Scientific
code, configurations, numerical content and external-asset links are unchanged
from 1.0.1.

## 1.0.1

This maintenance release replaces pre-publication wording with the verified public release state and links the five Zenodo research objects. Scientific code, configurations and numerical content are unchanged from 1.0.0.

## 1.0.0

This release supports the associated article on front-aware PINNs for CO2--brine displacement fronts. The reproducibility boundary is code and configuration inspection plus no-large-assets validation; full numerical reproduction requires the separately deposited tensors, checkpoints, processed data and simulator outputs identified in the associated Zenodo records.
