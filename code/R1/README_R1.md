# GSE R1 revision code (`code/R1`)

Trainer and helpers for the GEOEN46919 major revision. Derived from `code/K/pinn_experiment_M0_M7_BASE_leave_one_out.py`.
The networks, loss terms, schedules and the frozen V100 budget are the same. Every change requested by the revision
can be switched on or off in the run configuration.

| File | Content |
|---|---|
| `pinn_gse_r1.py` | trainer (one run = one JSON configuration, env `PINN_R1_CONFIG`) |
| `r1_config.py` | defaults, roles (M0–M7, LOO_*, N0–N7), case loading, validation, SHA-256 of the resolved configuration |
| `r1_models.py` | single / two-net / coarse-detail cores, output conventions (hard outlet, hard IC, pressure affine), checkpoint loader for evaluators |
| `r1_physics.py` | Corey kr, IC-FERST Brooks–Corey Pc, Darcy velocities with phase pressures, mass residuals, source-kernel well |
| `r1_fields.py` | permeability: constant, grid NPZ, GRF ln K binary, coarse projections |
| `r1_holdout.py` | label partitions (block/time, future time, budgets), shared with the evaluator |
| `eos_r1.py` + `configurations/R1/eos_r1_record.json` | CoolProp CO2 density at 400 K, sealed Chebyshev record with C¹ linear extension |
| `configurations/R1/cases/*.json` | H, K0, K1, K2, HQ2 (2× rate), HPC (Brooks–Corey Pc) |
| `slurm/run_r1_v100.slurm`, `slurm/run_r1_local.sh` | Maxwell V100 / workstation launchers |
| `tests/` | synthetic data, component tests, end-to-end CPU smoke over all roles and options |

## Changes (audit C1–C11)

- **C1 inflow:** v_t·n = S_inj·U_in/U_ref, i.e. the IC-FERST realised inflow; `physics.inj_flux_convention = legacy` restores 1.0.
- **C2 EOS:** CoolProp, no clamp; ρ and dρ/dp are continuous everywhere. Out-of-range rates are logged.
- **C3 pressure:**
  - `arch.p_scale/p_shift = data_std/data_mean` (training rows only)
  - `loss.data_p_norm = variance`
  - `arch.p_out_hard`
  - `loss.ic_p`, `loss.drop_t0_pressure_labels`
  - `sampling.near_well_fraction`
- **C4 initial conditions:** `sampling.inj_bc_delay_mult`, `arch.s_hard_ic`, `sampling.early_time_fraction`, `strategy.beta_curriculum`.
- **C5 roles:** `loss.{pde,fv,data_p,data_s,bc_flux,bc_labels,ic_p,ic_s,front,plume,pairgrad}`, `rar.enabled`, `arch.type/width/width_match`.
  - N0/N7 are plain two-net MLPs, parameter-matched to the N1–N6 network within 2 %.
- **C6 FV:** `fv.{h_tilde,n_cells,layout,quadrature,time_rule,dt_mult,w_max,start,ramp,w_water,front_band}`.
- **C7 partitions:**
  - `holdout.mode = block_time | future_time | ...`, `holdout.physics_window`, `holdout.label_budget`.
  - Partitions are applied before any data-derived quantity.
  - Codes are saved as `partition_codes.npy`, together with their SHA-256.
- **C8 cases:** permeability fields and projections, Pc as in IC-FERST, injection rate (U_ref = U_in), and T_ref per case.
- **C9 wells:** `physics.injection_model = source_kernel`. The injection well becomes a quarter-plane Gaussian CO2 source carrying the same total rate.
- **C10 provenance:**
  - `resolved_config.json` with its `resolved_sha256` / `science_sha256`.
  - SHA-256 of the code, data, EOS record, K field and partition.
  - Label and visit counts, `training_curve.jsonl`, `training_summary.json`.
- **C11 budget:** `budget.max_adam_iters`, `budget.wall_clock_s`, `budget.save_at`.

Each random stream has its own generator: data, interior, injection arc, outlet arc, walls, IC, FV and pairs.
With the same seed, roles therefore see identical label batches and identical boundary and IC samples.

## Run

```bash
export PINN_R1_DATA_ROOT=/path/to/data      # holds H/, K0/, fields/ ... as named in the case files
cat > run.json <<'J'
{"case": "H", "role": "N4", "seed": 0, "run_dir": "runs/H_N4_s0", "overrides": {}}
J
PINN_R1_CONFIG=run.json PINN_RUN_KIND=smoke python code/R1/pinn_gse_r1.py   # 200 iterations, compressed schedules
PINN_R1_CONFIG=run.json python code/R1/pinn_gse_r1.py                        # formal: 20000 iterations
PINN_R1_DRYRUN=1 PINN_R1_CONFIG=run.json python code/R1/pinn_gse_r1.py       # setup and label records only
```

Tests: `python code/R1/tests/test_r1_units.py`, then `python code/R1/tests/run_e2e.py <work_dir>`. The second script is a synthetic end-to-end test; it runs on a CPU in a few minutes. The minimal reproduction example of the manuscript is `examples/reproduce_H_N2_vs_N4.py` (see the top-level README).
