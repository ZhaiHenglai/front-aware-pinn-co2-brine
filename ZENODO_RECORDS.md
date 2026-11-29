# Public research objects

The manuscript's external research objects were published on 19 September 2026 as version 1.0.0. Each record is openly accessible and includes a file manifest and SHA-256 checksums.

| Package | Contents | DOI |
|---|---|---|
| A | Code-associated reproducibility materials, processed evaluation data and figure-source data | [10.5281/zenodo.22730180](https://doi.org/10.5281/zenodo.22730180) |
| B | H/K reference training tensors | [10.5281/zenodo.22736535](https://doi.org/10.5281/zenodo.22736535) |
| C | Trained model checkpoints | [10.5281/zenodo.22747231](https://doi.org/10.5281/zenodo.22747231) |
| D | Native IC-FERST outputs for homogeneous case H | [10.5281/zenodo.22748113](https://doi.org/10.5281/zenodo.22748113) |
| E | Native IC-FERST outputs for prescribed heterogeneous case K | [10.5281/zenodo.22748270](https://doi.org/10.5281/zenodo.22748270) |

Package A is the core record and declares Packages B--E as constituent parts. Packages B--E each identify Package A as the parent record.

## Revision R1 (November 2026)

The material of the revision (release 2.0.0 of this repository) is deposited as version 2.0.0 of Packages A-C; all files of version 1.0.0, which accompanied the original submission, are retained. Packages D and E are unchanged. The concept DOIs resolve to the latest version of each record.

| Package | Content added in version 2.0.0 | Version 2.0.0 DOI | Concept DOI |
|---|---|---|---|
| A | Revision code, run configurations and training summaries, evaluation outputs and references, 1D benchmark outputs, analysis tables, minimal-example output | [10.5281/zenodo.24636580](https://doi.org/10.5281/zenodo.24636580) | [10.5281/zenodo.22730179](https://doi.org/10.5281/zenodo.22730179) |
| B | Training data packages and simulator input decks and logs of cases K1, K2, HQ2 and HPC, and random permeability fields of K1 and K2 | [10.5281/zenodo.24636600](https://doi.org/10.5281/zenodo.24636600) | [10.5281/zenodo.22736534](https://doi.org/10.5281/zenodo.22736534) |
| C | Final checkpoints of all reported revision runs | [10.5281/zenodo.24636589](https://doi.org/10.5281/zenodo.24636589) | [10.5281/zenodo.22747230](https://doi.org/10.5281/zenodo.22747230) |

The native output dumps of the new simulations (8–71 GB per case) are not deposited; they can be regenerated from the input decks in Package B and are available from the authors on request. README_R1.md in the 2.0.0 records gives 23–71 GB, which is incorrect.
