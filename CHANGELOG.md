# Changelog

## 1.1.0 (2026-12)

Changes made during the revision of the Analytical Chemistry manuscript.

### Fixed
- `profile_ci`: the nuisance parameters were re-optimised with the channel weights frozen at
  their values at the optimum, while the likelihood was evaluated with re-estimated variances.
  The profile now maximises the same concentrated likelihood as `fit` (channel variances
  re-estimated to convergence at every profile point; `profile_deviance`). Interval ends are
  bracketed out to the parameter bounds and returned with a status: `bounded`, `unbounded`
  (end reported as -inf/+inf) or `failed` (NaN). Return type `ProfileCI` (still indexable as
  `[:2]`). Reported by Reviewer 2.
- Speciation (NumPy and JAX): the 2x2 Newton system used H00*H11 - H01^2, which cancels
  catastrophically when one complex dominates (e.g. H_T = G_T = 0.1 M, log K = 18). The
  determinant and the adjugate are now expanded over species (Cauchy-Binet) on scaled
  concentrations. Convergence additionally requires a Newton step below `xtol` = 1e-13
  (at most three polishing steps). Reported by Reviewer 2.
- Tests compared free concentrations with the default absolute tolerance of numpy (1e-8 M);
  all analytic comparisons are now purely relative.
- Licence metadata in pyproject.toml now reads GPL-3.0, as in LICENSE.

### Added
- `tests/test_numerics.py`: extreme constants and totals, zero-guest points, high powers,
  JAX residuals, unbounded profile ends.
- `bayes.sample_posterior(init_values=[...])`: one chain per user-supplied start (dispersed
  initialisation); divergences reported; `jax_speciation.set_solver_tol`.
- `jax_speciation.max_rel_residual` (diagnostic).
- `spectral`: shift laws `free_guest` and `total_guest`; `extra_states` (identifiable
  parameterisation of same-stoichiometry states); per-spectrum `baseline`; feasible GLS iterated
  until |delta rho| < `rho_tol` (was: three iterations); `SpectralFit.rho_iterations`, `.problem`.
- `benchmarks/bench_03b_update.py`: v1.1.0 coverage settings (corrected profile intervals,
  100 NUTS datasets per condition, Wilson intervals, paired widths) applied to existing results.
  Resumable blocks (`SHARD`, `MAX_BLOCKS`); idempotent aggregation.
- `requirements-lock.txt`; `joblib` and `mpmath` declared as dependencies.

### Changed
- `benchmarks/bench_03_uncertainty_coverage.py`: N_NUTS 30 -> 100; profile status columns;
  aggregation with Wilson intervals.
- `examples/analysis_experimental.py`: profile status, identifiable two-state spectral model.
