# GSE R1 evaluator v2.1 — evaluation protocol

`r1_eval.py` evaluates R1 checkpoints, archived checkpoints and the I0 interpolation baseline against an extracted
IC-FERST reference (`r1_refs.py extract`). Protocol-v1 metrics (Supplement D.2) are computed by the verbatim code in
`r1_eval_v1core.py`. The v2.1 additions are in `r1_metrics21.py`. This table is the recommended protocol (R6-8),
pre-registered at the G3 freeze (2026-11-04).

## Reference and common conventions
- **Reference**: IC-FERST nodal fields of the training pack, with rows at exactly each dump time. The crop rule is the trainer's (t ≤ analysis_t_max). Duplicate nodes are averaged. Mapping to grids: Delaunay linear interpolation, nearest fill outside the hull, S clipped to [0, 1].
- **Domain**: 5 m × 5 m quarter five-spot. Well disks r < 0.5 m are excluded everywhere.
- **Grids**: 128², 256², 500² (primary) and 512², all endpoint-inclusive. Area element dx² on the valid mask.
- **Times**:
  - Protocol targets: 0, 25, 50, 75 and 100 % of the span (for H and K the protocol-v1 seconds).
  - Early series: t = 0 plus 24 log-spaced dumps up to 15 % of the span.
  - Holdout times:
    - block_time validation window: 30, 32.5 and 35 %.
    - block_time test window: 50, 52.5, 55, 57.5 and 60 %.
    - future_time: 75 %, and 85, 90, 95 %.
  - Breakthrough window: every dump from 50 % of the span (v2.1). Protocol v1 uses t ≥ 24000 s for H/K.

## Metrics

| Group | Metric | Definition | Reviewer |
|---|---|---|---|
| Saturation (v1) | RelL2_S_nN | ‖S − S_ref‖₂ / ‖S_ref‖₂ on the N² grid, averaged over the 4 non-zero targets | R4-12 |
| | RMSE_S_band_nN | RMSE where 0.05 ≤ S_ref ≤ 0.30 (front band; primary endpoint) | R4-12 |
| | chamfer_L{0.10, 0.175, 0.25}_nN | Symmetric Chamfer distance between iso-contours (m). Conditional mean over targets where both contours exist; state counts kept | R2-10, R4-12 |
| | w1090_ratio, w_invslope_ratio, pos_mid_err_m | Front width (10–90 % of the local jump; inverse slope) and mid-level position along 9 rays (15°…75°), relative to the reference rays. G8: w1090 spans the rarefaction (≈2.9 m on H) and is insensitive to shock smearing; the inverse-slope ratio grows with ray sampling (M7: 3.0 at 201 points, 8.9 at 1601) | R2-10, R6-3 |
| Front smearing (G8, v2.1) | sigma_eq_m_n201, sigma_eq_m_n801, wis_ratio_n* | Equivalent Gaussian smearing σ_eq: the σ at which the reference ray profile, convolved with a Gaussian, has the model's inverse-slope width. Per ray, averaged over the 9 rays × 4 targets. Independent of sampling (archived M7 0.073 / 0.070 m at 201 / 1601 points); replaces the raw width ratio as the front-width endpoint | R2-10, R6-3 |
| | E_inv_nN | Inventory error, divided by the peak reference inventory | R4-7 |
| Pressure (v1) | p_rmse/bias/debiased/range_ratio/slope/corr | On native nodes. Range ratio = predicted range / reference range | R2-6, R4-5, R6-2 |
| | gradp_rel_l2, gradp_ratio_{brine, plume} | ∇p on the 256² grid (np.gradient for both fields) far from the wells | R4-5 |
| | inlet_ut_ratio | Total Darcy inflow on r = 0.501 m relative to U_in. Reference value from a radial log fit | R4-1 |
| EOS (v1) | frac_p_below/above_range | Fraction of predicted pressures outside the EOS fitting range | R2-7, R4-6 |
| Breakthrough | E_bt (v1); t_bt21, bt21_state, E_bt21, E_bt21_kind, ring_S_rmse (v2.1) | Ring 0.5–1.0 m around the producer; threshold 0.05. v2.1 states: observed / left-censored / right-censored. Right-censoring gives a lower bound (t_end − t_bt). ring_S_rmse is threshold-free | R4-12 (G6) |
| Holdout regions (G10) | reg_{train, val, test, test_space_only, test_time_only, test_both}_{RMSE_S, RMSE_S_band, RMSE_p_MPa} | Geometric regions of the run's holdout design (r1_holdout.region_masks, identical to the training partition), pooled over the holdout times. Native-node versions in the region rows | R4-9, R4-11, R4-13 |
| False plume (G2) | FP0_Smax, FP0_area_S{0.05, 0.10, 0.175}, FP0_inv_m2, FP0_teq_s, FP0_req_m_S0175 | At t = 0: max S, areas above the thresholds, inventory ∫S dA, equivalent injection time (inventory ÷ reference inventory rate), equivalent quarter-circle radius | R2-10, R4-7 |
| | FP_tau_rel10_s, FP_tau_rel25_s (+ _censored), FP_rel_excess_first | Duration of the false plume: earliest early time from which the excess inventory outside the reference plume, ∫(S − S_ref)₊ dA where S_ref < 0.01, stays below 10 % / 25 % of the reference inventory | R2-10, R4-7 |
| | FP_tau_s, FP_mean_A_false_m2 | False area = area of S > 0.05 where S_ref < 0.01; absolute duration (> 0.01 m²) and time-mean false area. These also count ordinary front smearing ahead of the reference front | R2-10, R4-7 |
| Velocity (G5) | vel_ut_rel_l2, vel_uc_rel_l2, vel_ut_angle_deg, vel_ut_ratio_{brine, plume}; vel_gradp_rel_l2_s, vel_ut_rel_l2_s | u_t = −K(λ_t∇p + λ_c∇Pc), u_c = −Kλ_c(∇p + ∇Pc) from (p, S) on the 256² grid. Same operator for prediction (model K) and reference (reference K). Far field r > 0.7 m. The _s variants Gaussian-smooth p (σ = 3 cells, 0.059 m) before differentiating: this removes the element-scale gradient noise of the interpolated reference, which otherwise sets a floor of ≈0.65 on the unsmoothed L2 errors | R4-5, R2-6 |
| Global closure (G10) | closure_c_rel_last/maxabs, closure_w_rel_maxabs | M(t) − M(0) − ∫(in − out − walls) dt per phase. Divided by injected CO₂; 512² area (cut cells 4×4), Gauss–Legendre arcs/edges, 241 times | R2-5, R4-4 |
| | leak_rel_inflow_mean, inflow_over_target_mean, outflow_over_target_mean | Wall flux ÷ inflow; well fluxes ÷ target (S_inj·U_in on the quarter arc) | R4-4 |
| Well fluxes (G5) | E_inj_rel_last, E_prod_rel_inj_last, ref_prod_frac_pre_bt_maxabs | Cumulative injected and produced CO₂ mass versus the reference. Reference: I(t) = ∫ρ(p_in)S_inj U_in(πR/2)dt, P(t) = I(t) − [M(t) − M(0)]. The pre-breakthrough reference production checks the reference closure | R4-5, R2-6 |
| Local balance (G4) | LB_med_abs_rc_h{128, 64, 32, 16}, LB_p90_abs_rc_h64, LB_med_abs_rc_h64_{front, plume}, LB_med_abs_rw_h64, LB_p90_abs_rw_h64, LB_med_abs_rc_h64_dt4, LB_mean_rc_h64 | Independent control-volume balance of each phase on a fixed 32 × 32 lattice of CVs (size h̃), over [t − Δt, t] at the 4 targets. Quadrature: 4×4 Gauss storage, 4-point Gauss faces, 2-point Gauss in time. R̂ = R / (\|Δstorage\| + ∫∮\|flux·n\|). Δt = FV Δt and 4 × FV Δt. Classes by reference S at the CV centre (brine / front / plume). The CO₂ balance is summarised over CVs that hold CO₂ (front + plume); brine-only CVs carry no CO₂ flux, so their relative imbalance is noise. The brine balance is summarised over all CVs. Verified against the volume integral of the strong-form residual to 1e-13 | R4-3, R3-d |
| Baseline (G1) | I0 rows | Space–time linear interpolation of the same training labels: per-level Delaunay + linear in time; Delaunay in (x, y, t) for label budgets; persistence beyond the last labelled time. Analytic IC/BC labels added in budget mode | R2-3, R4-14 |

## Reporting rules (pre-registered)
- **Primary endpoints**:
  - front-band RMSE (500²)
  - conditional Chamfer at 0.175
  - front smearing σ_eq (replaces the w1090 / inverse-slope ratios; see G8)
  - CO₂ closure / injected
  - wall leakage / inflow
  - pressure RMSE and ∇p relative error
- **Secondary endpoints**:
  - RelL2_S
  - censored breakthrough
  - inventory
  - inflow / target
  - false-plume set
  - local balance at h̃ = 1/64
  - velocity
- **Sensitivity**: thresholds 0.10/0.175/0.25 and grids 128/256/512. For confirmatory runs, every endpoint is reported per holdout region; claims about generalisation use the test regions only.
- **Statistics**: seed-paired differences (same seed and label stream across roles) with bootstrap CIs over seeds.
- **Units**: time-normalised percentages are stated as a fraction of the reference time span; areas in m², masses in kg per m of thickness.

## Commands
```
python r1_refs.py extract --pack PACK --out REF --t-max T [--targets-s a,b,...] --workers 6
python r1_eval.py --case H|K|<name> --ref21 REF --out OUT --tag TAG --ckpts 'runs/*/model_*final.pt' [--i0 run.json ...]
```
