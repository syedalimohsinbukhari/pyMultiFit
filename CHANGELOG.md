# Changelog

All notable changes to `pyMultiFit` are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [2.0.1] - 2026-12-29

**PRs:** [PR #164]

### Added

- Support for Python 3.13 and 3.14, both tested in CI.

### Changed

- Requires `plotez>=0.5`, which keeps the labels and title already on an axis; the internal workaround for this was removed.

### Fixed

- `FitPlotter.plot_residuals()` keeps the title already on the axis with `plotez` 0.5, which would otherwise blank it.

## [2.0.0] - 2026-10-23

**PRs:** [PR #107], [PR #114], [PR #116], [PR #120], [PR #123], [PR #124], [PR #125], [PR #126], [PR #128], [PR #140], [PR #141], [PR #152] · **Issues:** [issue #89], [issue #90], [issue #91], [issue #94], [issue #95], [issue #97], [issue #99], [issue #100], [issue #115], [issue #117], [issue #118], [issue #119], [issue #121], [issue #127]

🎓 *Entries marked with a scholar hat were contributed by **Ahmed Bin Jawwad**, an intern at the Space and Astrophysics Research Lab (SARL), National Center of GIS and Space Applications (NCGSA), Institute of Space Technology (IST), Islamabad, Pakistan (Jul 6 – Aug 28, 2026).*

### Added

#### Code

- Added `QExponentialDistribution` and `StudentsTDistribution` to `pymultifit.distributions.generalized`, both importable from `pymultifit.distributions` as well. 🎓
- Added `SymmetricGeneralizedNormalDistribution.logpdf()` and `logcdf()`; the class had none and inherited the `BaseDistribution` stubs, which return `None`.
- Added `QExponentialDistribution.to_scipy_params()`, which returns the `c`, `loc` and `scale` of the equivalent `scipy.stats.genpareto` (`c = (q - 1) / (2 - q)`, `scale = 1 / ((2 - q) * rate)`) and raises `ValueError` for `q >= 2` or `rate <= 0`; it replaces the helper `q_exp_to_gen_pareto` of `distributions.utilities_d`, which was never released.
- Added Gumbel PDF/log-PDF/CDF/log-CDF utility functions (`gumbel_pdf_`, `gumbel_log_pdf_`, `gumbel_cdf_`, `gumbel_log_cdf_`) to `distributions.utilities_d` — note: only the standalone utility functions shipped, not a public `GumbelDistribution` class.
- Added a new `pymultifit.plot` subpackage (`FitPlotter`, `qq_compare`) providing fit and residual plots, Q-Q plots, confidence-interval bounds, prediction intervals, parameter-correlation plots, and gridlines on plot axes, exposed via a cached `BaseFitter.plotter` property. `FitPlotter` is built from an immutable `FitResult` and has no dependency on the fitter classes.
- `rng_engine` takes a NumPy `Generator` or an integer seed for a new one, `None` draws fresh entropy, in `compute_ci_bounds()`, `BaseFitter.confidence_intervals()` and the data generators (`multi_gaussian()` and the other `multi_*` functions, `multiple_models()`; for the generators `None` keeps NumPy's global state, so `np.random.seed` still works). Pass one `Generator` to several calls for reproducible and independent draws; a new generator from the same integer repeats them. The prediction intervals take `pi_levels`.
- Added `pymultifit.ci.compute_ci_bounds`, which computes bootstrap confidence intervals (overall and per-component) from a `FitResult` into a `ConfidenceIntervals` object, evaluating every component once per bootstrap sample (the total is their sum, so asking for both the overall and the individual intervals costs no more than the individual ones). `BaseFitter.confidence_intervals()` is the shortcut on a fitter and only computes, `FitPlotter.plot_confidence_intervals(ci)` only draws, so nothing is repeated between the two.
- Added `pymultifit.ci.ConfidenceIntervals` and `Band`: a result that describes itself (the exact `levels` in percent, the `x` values, `n_bootstrap`, and `overall` / `individual` bands as `{level: Band}`, `None` for a part that was not computed), read-only, with `band(level, component=None)` and `as_dict()` for the flat `x_range` / `overall_ci_<level>` / `individual_ci_<level>` layout. Levels are floats (`99.5` and `99.7` stay apart instead of both becoming `100`), the plotter draws what the object holds and raises a `ValueError` for a part that was not computed. `pymultifit.ci.normalize_levels` is the one parser of interval levels given as percentages or decimals (`95`, `95.0`, `0.95`, `[68, 95, 99.7]`, NumPy integers), shared by the confidence and the prediction intervals.
- Added `pymultifit.result` with `FitResult` and `Component`, an immutable description of a fit (data, parameters, covariance, additive components, parameter labels) providing `model()`, `residuals()`, `component_curve()`, `errors` and `slices()`.
- Added `BaseFitter.to_result()` (overridden by `MixedDataFitter`) to build a `FitResult` from the current state of a fitter; it also works before `fit()`.
- Added frozen-parameter fitting support across fitters, with auto-padding of a `pn_par`-length `frozen` mask to `n_par` length (emits a `UserWarning`).
- Added an `is_scatter` option to `dry_run()`/plotting methods to render raw data as a scatter plot instead of a line.
- Added `pymultifit.exceptions` module (`pyMultiFitErrors`, `AxesError`), also exported from the package root.
- Added `BaseFitter.get_residuals()`, the residuals `y - model` of the current fit (`RuntimeError` before `fit()`).
- Added `pymultifit.typing` module (`ArrayLike`, `NDArray`, `Params_`, `RaggedParams`).
- `MixedDataFitter` can now infer `model_list` from `model_dictionary` keys when `model_list` is omitted.
- `BaseFitter.fit()` accepts a flat list of initial guesses for one or several fits, split by `n_par` (a length that `n_par` does not divide raises `ValueError`), so a single model no longer needs a list of tuples; the list-of-tuples form still works, and `MixedDataFitter.fit()` still takes one sequence per component.

#### Docs

- Added extensive new examples: `examples/frozen_basefitter.py`, `examples/frozen_mixedfitter.py`, `examples/residuals_gaussian.py`, `examples/residuals_mixed.py`, and an `examples/plot_mechanics/` series covering fit/residual/CI/QQ/prediction-interval/parameter-correlation plotting.
- The `qexponential` example uses `QExponentialDistribution.to_scipy_params()`.

#### Other

- The accuracy benchmark (`benchmarks/accuracy.ipynb`) uses `QExponentialDistribution.to_scipy_params()`.

### Changed

#### Code

- Unified all library docstrings to NumPy style throughout `distributions`, `fitters`, and `generators`, including a documentation/typing rework of `JohnsonSUDistribution`. 🎓 (majority)
- Overhauled type hints across the codebase to modern `X | None` / `from __future__ import annotations` syntax; consolidated ad-hoc type aliases into `pymultifit.typing`.
- `MixedDataFitter` now subclasses `BaseFitter` instead of duplicating its logic, unifying residual/CI/plotting support across all fitters.
- Swapped the `deprecated`/`Deprecated` (`deprecated.sphinx`) dependency for `deprecation`; internal `mark_deprecated`/`md_scipy_like` helpers reworked accordingly.
- The functions in `distributions.utilities_d` no longer hide NumPy warnings behind the `suppress_numpy_warnings` decorator, which cost about 2-5 µs per call (up to ~10% of a single-point evaluation). They now evaluate only where the result is defined and use the warning-free `scipy.special` routines (`xlogy`, `log1p`), and a test keeps them warning-free. Where `exp(-y)` or `|y|**beta` overflows (the far tails of the Gumbel and symmetric generalized normal functions) the result is the same `-inf` / `0` that NumPy and SciPy give, silently, not a finite stand-in of about ±1.6e308 (the Gumbel functions are 6-11 % slower for it, the symmetric generalized normal ones unchanged).
- The confidence intervals evaluate a given `x_range` together with the fitted data's `x` and keep the `x_range` part. The amplitude of an unnormalised distribution is the height of its peak on the array it is evaluated on, so a component's value at an `x` depends on the other `x` evaluated with it, and a window that leaves out a component's peak used to rescale that component's tail to its full amplitude (the median of the band was off by 9.6 on a peak of 10 for a window containing only one of two peaks). The default grid, which spans the data range and uses their minimum and maximum (not the first and last element, which was wrong for unsorted data), is unchanged. 5000 bootstrap samples on 1000 points take 0.8 s for the overall band and 1.1 s with the individual bands as well (2.3 s before).
- Faster distribution functions: the PDF, log-PDF, CDF and log-CDF of the arcsine and beta distributions, `log_normal_cdf_` and `chi_square_pdf_` evaluate the expensive part (`power`, `arcsin`, `betainc`, `log`) only where the result is defined, inside the support, and fill the rest with the constants (`out=` / `where=` or boolean indexing instead of evaluating a stand-in value everywhere); `beta_pdf_` and `beta_log_pdf_` also compute only the form they return, they used to compute both. The outputs are bit-identical to the previous ones, including for `nan`, `inf` and the support boundaries.
- `uniform_log_cdf_` and `q_exponential_log_cdf_` take the logarithm with a masked `log` (`_log_pos`) instead of `xlogy(1.0, a)`, which is about a quarter faster on large arrays and warning-free.
   - Measured as multifit time / scipy time (median over the 12 largest of 50 sizes up to 10⁶ points, `x` from the machine epsilon to 10) on an AMD Threadripper PRO 5955WX and an Intel i7-3720QM:
     - The beta PDF went from about 2× slower than scipy (ratio 1.9-2.3) to about 1.5× faster (0.55-0.67). The beta CDF improved by 16-62 % and the arcsine CDF by 56-68 %.
     - On the Threadripper the arcsine PDF and the Laplace CDF went from 0.58 to 0.34 of scipy's time (about 40 % faster) against the commit before the warning decorators were removed.
- The math constants of `pymultifit/__init__.py` (`LOG`, `EXP`, `LOG1P`, `SQRT`, `XLOGY`, `INF`) are used throughout the distributions, fitters and plots instead of the NumPy / SciPy names, with `LOG1P` only where the argument is provably above -1.
- The Q-Q plots compute their quantiles with SciPy and NumPy (the result is pinned by a test against the values `statsmodels` gave).

#### Docs

- Added a plotting guide (figures generated at build time) and API pages for `pymultifit.plot`, `pymultifit.result` and `pymultifit.ci`.
- The `MixedDataFitter` page now lists all supported models; installation instructions and dependency lists were updated.
- A Reproducibility page explains `rng_engine` and the one-generator rule.
- The benchmarks page now reports the measured results (all 48 PDF / CDF combinations are faster than SciPy) and how to reproduce them.
- The distributions overview explains that the amplitude of an unnormalised distribution is the peak height on the evaluated array (and that `normalize=True` does not depend on it).
- The confidence-interval page describes `ConfidenceIntervals`.
- The distributions table no longer lists the scaled inverse chi-squared distribution as a second q-exponential or leaves out Student's t.
- `CONTRIBUTING.md` and the README install from `requirements-dev.txt` / `environment-dev.yaml` (conda instructions added), and the README shows the `plotter`.
- Renamed `examples/gamma_sr.py` to `examples/gamma.py`.
- Added API pages for `pymultifit.exceptions` and `pymultifit.typing`, and the function aliases (`EXP`, `LOG`, `LOG1P`, `SQRT`, `XLOGY`, `INF`, `NAN`, `NAN_DICT`) to the constants page.

#### Other

- Swapped the plotting dependency `mpyez` for `plotez` (`LinePlotConfig`, `plot_xy`).
- Added dev tooling (`pytest-cov`, `nox`, `uv`, `pylint`, `isort`, `tqdm`, `pyqt6`, `docutils<0.21`).
- The publish workflow and `noxfile.py` use Python 3.10 (they still named 3.9, which `requires-python` no longer allows); `noxfile.py` no longer installs the removed `Deprecated` package.
- Relaxed the `numpy<2.1.0` upper version pin to an unconstrained `numpy` dependency.
- `statsmodels` is no longer a runtime dependency; it stays in the `dev` group for the benchmarks.
- Reworked the dependency files: `environment[dev].yaml` and `requirements[dev].txt` are now `environment-dev.yaml` and `requirements-dev.txt`, `requirements.txt` holds the runtime dependencies only (exported with `uv`), the runtime `environment.yaml` matches `pyproject.toml` (`deprecation`, `plotez`; no `tqdm`), `update_requirements_doc.py` was removed, and a test keeps the environment files in sync with `pyproject.toml`.
- Benchmarks: `benchmarks/run_benchmarks.py`, `bench_env.py` and `compare_runs.py` run the speed benchmark reproducibly (threads and core pinned, environment recorded in `env.json`, one result folder per machine and commit in `benchmarks/results/`) and compare two runs with a noise-aware verdict; `benchmarks/SPEED_SUMMARY.md` summarises the beta and arcsine change. `accuracy.ipynb` explains that the spike in the Laplace log-PDF plots comes from `scipy`, whose `laplace.logpdf` loses digits from `x` of about 729 and returns `-inf` from about 745, and `benchmarks/laplace_logpdf_underflow.py` shows it against the exact value. The arcsine variation scripts and their plots were removed, and the `q_exponential_check.ipynb` / `student_t_check.ipynb` notebooks moved to `benchmarks/checks/`.
- Corrected the author's ORCID in `CITATION.cff` (the three places that carried the old identifier).

### Fixed

#### Code

- `laplace_log_pdf_` returned `-inf` far in the tails (more than ~745 scale units from the mean) instead of the correct large negative value.
- `sym_gen_normal_pdf_`, `sym_gen_normal_log_pdf_`, `sym_gen_normal_cdf_` and `sym_gen_normal_log_cdf_` now return NaN for a non-positive `shape` (like the other distributions reject invalid parameters) instead of dividing by zero.
- `GammaDistribution.stats()` returned `mode = 0` for shape < 1 regardless of `loc`; it now returns `loc`.
- `stats()` of all distribution classes was audited with warnings as errors over wide and extreme parameter grids (`test_no_numpy_warnings.py`), which found and fixed:
  - `SkewNormalDistribution.stats()` raised `ZeroDivisionError` for `shape=0` (a normal distribution) and returned NaN for shapes as small as 5e-324.
  - `ScaledInverseChiSquareDistribution.stats()` raised `ZeroDivisionError` for `df=2` and `df=4`; it now returns `inf` where the mean (`df <= 2`) or the variance (`df <= 4`) does not exist.
  - `SymmetricGeneralizedNormalDistribution.stats()` warned for `scale <= 0` or `shape <= 0` (it now returns the NaN values) and for a huge scale (it now overflows silently to `inf`, the correct variance).
  - `QExponentialDistribution.stats()` raised `ZeroDivisionError` for `rate=0`; it now returns NaN values for `rate <= 0`.
  - `JohnsonSUDistribution.stats()` warned about the overflow of `sinh`, `cosh`, `exp` and `expm1` and returned NaN for `gamma=0` (`inf * 0`); it now returns `xi` as the mean.
  - `LogNormalDistribution.stats()` returned NaN with a warning for a huge `mu` with a tiny `std` (`exp(std**2) - 1` rounded to 0, it now uses `expm1`) and raised `OverflowError` for `mu` above about 1e154, where scipy returns `inf`.
- `sym_gen_normal_pdf_` with `normalize=False` (the default of `SymmetricGeneralizedNormalDistribution`) applied the log scaling to the density, `log(amplitude) + pdf - max(pdf)`, so the result was not a density (it peaked at `log(amplitude)`, was negative in the tails and did not scale with the amplitude); it is now `amplitude * pdf / max(pdf)` like the other distributions. This was already wrong in 1.0.9.
- `sym_gen_normal_cdf_` (and so `sym_gen_normal_log_cdf_`) lost the left tail: `0.5 - 0.5 * P` is exactly 0 as soon as the regularized incomplete gamma function `P` rounds to 1, so the CDF was 0 and the log-CDF `-inf` from `x = -8.5` on for `shape = 2` where the values are 1e-45 and -103.6 (and had a relative error of about 1e-4 for `shape = 0.5` at `x = -1000`). The left half is now `Q / 2` with the upper function `gammaincc` and agrees with `scipy.stats.gennorm` to about 1e-15, the right half still uses `gammainc`. The left half costs about 40 % more time (1e6 points, `shape = 2`: 192 to 271 ms), still less than SciPy's 400 ms.
- Q-exponential: `q_exponential_pdf_`, `q_exponential_log_pdf_` and `q_exponential_cdf_` returned NaN for `q <= 0` although every `q < 2` is valid (`q` was checked like a positive-only shape parameter); `q_exponential_cdf_` returned NaN instead of 1 beyond the upper end of the support when `q < 1` (the argument of `log1p` fell below -1); `QExponentialDistribution.stats()` had a variance without the `(2 - q)` factor, `(2 - q) / (rate**2 * (3 - 2q)**2 * (4 - 3q))` is the value `scipy.stats.genpareto` gives. `test_qExponential_d.py` checks the distribution against `genpareto`.
- Plot behaviour: `show_individuals=True` draws the total fit with the dashed components on top of it, also for a model of one component; `axes=` takes a tuple, a list or the array `plt.subplots(2, 1)` returns; `plot_fit_and_residuals(is_scatter=...)` takes a pair `(fit_panel, residual_panel)` or one bool for both panels; `plot_residuals()` labels its y axis `y - ŷ`, like the residual panel; the legends of confidence and prediction intervals show the exact level (`99.7% PI`, not `100% PI`, which would be an infinite band); `save_plot()` forwards `bbox_inches` and `format` to matplotlib and treats a dot followed by digits (`fit_0.5`) as part of the name.

#### Docs

- Corrected the `GammaDistribution` and `GammaFitter` documentation: `scale` is scipy's `scale` (the rate is `1/scale`), not a rate, and the stale `SR`/`SS` and `λ` wording was removed.
- Docs: replaced the removed `GAMMA_SR` / `GAMMA_SS` constants with `GAMMA` in the constants reference.
- Docs: the import lines of the BetaPrime page (module `betaPrime_d`) and the folded-normal fitter page (`FoldedNormalFitter`, not `FoldedNormalFitters`) were wrong, and the exponential fitter page named `pymultifit.fitters.utilities_d` instead of `pymultifit.distributions.utilities_d`; `test_docs_imports.py` now runs every `pymultifit` import line of the docs and the README.

#### Other

- Benchmarks: `cdf_pdf_plots` timed the PDF twice, so every "CDF" timing CSV held PDF timings; timing now uses 3 warm-up calls and the median. Timings produced before the fix must not be compared with newer ones.

### Breaking Changes

#### Code

- Removed the top-level type aliases `pymultifit.OneDArray`, `ListOrNdArray`, `ParamTuple`, `Params_` from `pymultifit/__init__.py`, replaced by `pymultifit.typing.{ArrayLike, NDArray, Params_, RaggedParams}`. Code importing these names from the package root will break.
- Removed the deprecated `scipy_like()` classmethod from every distribution in `pymultifit.distributions` (including `generalized`), along with its `md_scipy_like` decorator helper (`pymultifit.mark_deprecated`'s companion, which was made private as `_md_scipy_like` earlier in this release and is now gone entirely); use `from_scipy_params()` instead, which takes the same arguments.
- Removed `BaseFitter._covariance()`; covariance is now accessed via the `covariance` attribute directly.
- Removed `pymultifit.suppress_numpy_warnings`, the decorator that wrapped a function in `np.errstate(all="ignore")`; the distribution functions do not need it any more, and `LogNormalDistribution.stats()` silences the one overflow it expects locally.
- Removed `BaseFitter._format_param()`; the same formatting lives in `FitPlotter._format_param()`.
- `BaseFitter.plot_fit()` renamed its `title` argument to `plot_title`, so `plot_fit(title=...)` raises a `TypeError`. The order of the arguments is now `show_individuals, x_label, y_label, plot_title, data_label, fit_label, is_scatter, axis` and the labels default to `"X"`, `"Y"`, `"Plot"`, `"Data"` and `"Total Fit"` instead of `None`, pass them by keyword. `MixedDataFitter` no longer has its own `plot_fit()`, `get_fitted_curve()` and `get_value_error_pair()`, it inherits the ones of `BaseFitter`.
- `distributions.utilities_d.johnsonSU_pdf` is now `johnsonSU_pdf_`, like the other functions of the module, and `preprocess_input` was removed (both were in `__all__`).

#### Other

- Dropped Python 3.9 support — `requires-python` raised from `>=3.9` to `>=3.10`; added a 3.12 classifier.
- Replaced the `mpyez` plotting dependency with `plotez`; external code importing `mpyez.backend.uPlotting.LinePlot` / `mpyez.ezPlotting.plot_xy` through pyMultiFit's imports will need to switch to `plotez`.


## [1.0.9] - 2025-11-03

**PRs:** [PR #112] · **Issues:** [issue #110]

### Added

- Added `JohnsonSUDistribution` (PDF, log-PDF, CDF, log-CDF).
- Exported shared math constants (`PI`, `SQRT_TWO`, `TWO_BY_PI`, etc.) from the top-level `pymultifit` package for reuse across distributions.

### Changed

- Moved shared math constants out of `distributions/utilities_d.py` into the top-level package namespace and updated `BetaPrimeDistribution`, `BetaDistribution`, `ExponentialDistribution`, `FoldedNormalDistribution`, `HalfNormalDistribution`, and `SkewNormalDistribution` to reuse them instead of recomputing inline.
- Minor formatting cleanup (PEP 8 spacing) across several distribution files.

### Breaking Changes

- `ExponentialDistribution.stats()` no longer includes a `mode` key in its returned dict.

## [1.0.8] - 2025-11-02

📄 **Milestone:** adds `CITATION.cff` and the DOI / pyOpenSci / JOSS status badges — marks the project's [Zenodo release](https://doi.org/10.5281/zenodo.17273507) and its paper submission to the [Journal of Open Source Software](https://github.com/openjournals/joss-reviews/issues/9295), following the [pyOpenSci peer review](https://github.com/pyOpenSci/software-submission/issues/233) completed in [1.0.7].

**PRs:** [PR #105], [PR #106], [PR #111] · **Issues:** [issue #109]

### Added

- Added `BetaPrimeDistribution` with full PDF/CDF/log-PDF/log-CDF support (`beta_prime_pdf_`, `beta_prime_cdf_`, `beta_prime_log_pdf_`, `beta_prime_log_cdf_`), an example script, tests, and a docs stub.
- Added the `OneDArray` type alias (`Annotated[NDArray[np.float64], "1D array"]`) as a precise 1D-array type hint, now used across distribution/fitter/generator public signatures.
- Added `CITATION.cff` and DOI / pyOpenSci peer-review / JOSS submission status badges to the README.

### Changed

- Migrated public method/function signatures across all distributions, fitters, and generators from the loose `ListOrNdArray` alias to the new `OneDArray` type hint (`ListOrNdArray` itself remains defined and importable).
- Removed the hand-maintained `utilities_d.pyi` stub file in favor of inline type hints.
- Reformatted code across distributions/fitters/examples (consistent double-quoted strings, condensed multi-line calls) — no behavioral change.
- Updated figures and section headings in the JOSS paper draft (`inst/paper.md`) and removed redundant figure captions from markdown images.

### Fixed

- Corrected `ChiSquareDistribution`'s docstring, which incorrectly referenced a nonexistent `GammaDistributionSR` class and misstated the shape/scale relationship to `GammaDistribution`.

### Breaking Changes

- `BetaDistribution.__init__` no longer raises `NegativeAmplitudeError`, `NegativeAlphaError`, or `NegativeBetaError` for invalid `amplitude`/`alpha`/`beta` values — the validation checks were removed with no replacement, so previously-invalid constructor calls now silently succeed.

## [1.0.7] - 2025-10-05

📄 **Milestone:** completes the [pyOpenSci peer-review cycle](https://github.com/pyOpenSci/software-submission/issues/233) — 39 review-response commits over Software Review issue #233 (May–Oct 2025) — and lands the initial JOSS paper draft (`inst/paper.md`, `inst/paper.bib`), paving the way for the [1.0.8] Zenodo/JOSS submission milestone.

**PRs:** [PR #92], [PR #104] · **Issues:** [issue #88], [issue #101], [issue #102]

### Added

- Added a unified polynomial distribution/fitter family: `LineFunction`, `QuadraticFunction`, `CubicFunction` backend classes and a public `polynomial_f.py` fitter.
- Added a `generalized` distributions subpackage housing `SymmetricGeneralizedNormalDistribution` and `ScaledInverseChiSquareDistribution`.
- Added `.pyi` type-stub coverage for `distributions/utilities_d.py`, plus package-wide type hints/annotations across all distribution and fitter classes.
- Added `mark_deprecated`/`md_scipy_like` decorators and `INF`/`LOG` shorthand constants to the top-level package.
- Added a `noxfile.py` task runner, `CONTRIBUTING.md`, and `update_requirements_doc.py` developer tooling, in response to pyOpenSci review feedback.
- Added the initial JOSS paper draft (`inst/paper.md`, `inst/paper.bib`) and `paper/` example scripts (`distribution_.py`, `mg_fitter.py`, `mixed_paper.py`) supporting the submission.

### Changed

- Consolidated build metadata into `pyproject.toml` and removed the legacy `setup.py`, addressing pyOpenSci packaging requirements.
- Refactored `distributions/utilities_d.py` and `MixedDataFitter` internals (`mixed_f.py`) — the latter split its monolithic `_instantiate_fitter` into `_instantiate_bounds`/`_instantiate_class`/`_instantiate_n_par` — without changing public `fit()`/`plot_fit()` call signatures.
- `BaseFitter.__init__` now runs input validation via a new `sanity_check` helper before storing `x_values`/`y_values`.
- Broad typing/formatting pass across all distributions and fitters (explicit return types, `ArrayLike`/`NDArray` typing) as part of the pyOpenSci review cycle.
- Reworked `generators/generators.py` and its `__init__.py` exports.

### Fixed

- Corrected inconsistent `show_individuals` keyword usage between `plot_fit` and its internal plotting call site in `BaseFitter`.

### Breaking Changes

- Merged `GammaDistributionSR` and `GammaDistributionSS` into a single `GammaDistribution`; the `GAMMA_SR`/`GAMMA_SS` string constants were replaced by one `GAMMA` constant.
- Removed the public `Line` distribution (`distributions/others.py`) in favor of the new `LineFunction` class; removed the free-function `backend/polynomials.py` module (`line`/`quadratic`/`cubic` functions) in favor of class-based `backend/polynomial_d.py`.
- Moved `ScaledInverseChiSquareDistribution` out of `distributions/scaledInvChiSquare_d.py` into `distributions/generalized/`, changing its import path.
- Renamed top-level type aliases: `fArray` removed (replaced by direct `np.ndarray`/`ArrayLike` typing), `listOfTuplesOrArray` → `Params_`, `oFloat` → `OptionalFloat`.

## [1.0.6] - 2025-03-09

**PRs:** [PR #86] · **Issues:** [issue #87]

### Fixed

- Corrected `ExponentialDistribution` PDF/log-PDF/CDF to consistently use the reparameterized scale `θ = 1/λ`, fixing an inconsistency with the underlying GammaSR-based implementation.
- Added `np.errstate(divide='ignore')` guards around `np.log(cdf_)` in `beta_log_cdf_` and `chi_square_log_cdf_` to suppress spurious divide-by-zero warnings at distribution boundaries.

### Changed

- Extracted a shared `_plot_fit()` helper (`fitters/utilities_f.py`) used by both `BaseFitter.plot_fit()` and `MixedDataFitter.plot_fit()`, removing duplicated plotting code.
- `plot_fit()` gained an `axis: Optional[Axes]` parameter on both fitters, allowing the fit to be drawn onto an existing matplotlib axes instead of always creating a new figure.

### Breaking Changes

- `BaseFitter.get_fit_values()` and `MixedDataFitter.get_fit_values()` renamed to `get_fitted_curve()`.
- `BaseFitter.plot_fit()` parameter `show_individual` renamed to `show_individuals` (now consistent with `MixedDataFitter`).
- `MixedDataFitter.plot_fit()` no longer returns a `(fig, plotter)` tuple — now returns just `plotter` (matching `BaseFitter`), and dropped the `figure_size` parameter.

## [1.0.5-experimental] - 2025-03-05

### Changed

- Minor internal type-hint touch-up in `BaseFitter` (no functional change).

## [1.0.4-experimental] - 2025-03-05

**PRs:** [PR #81], [PR #82], [PR #84] · **Issues:** [issue #83]

### Added

- Added `GeneralizedNormalDistribution` (symmetric generalized normal) class.
- Added `ScaledInvChiSquareDistribution` class.
- Added `log_pdf_`/`log_cdf_` functions across nearly all distributions in `utilities_d.py` (ArcSine, Beta, ChiSquare, Exponential, FoldedNormal, GammaSR/SS, Gaussian, HalfNormal, Laplace, LogNormal, ScaledInvChiSquare, SymGenNormal).
- Added benchmark summary reporting and new ArcSine accuracy/speed benchmark scripts.
- Added new test modules: `test_gen_norm.py`, `test_scaledInvChiSquare_d.py`, shared `base_test_functions.py` helper.

### Changed

- Reorganized the docs source tree: distribution/fitter/generator/benchmark `.rst` stubs moved into dedicated `distributions/`, `fitters/`, `benchmarks/` subfolders.

## [1.0.3] - 2025-01-14

**PRs:** [PR #80] · **Issues:** [issue #66], [issue #67]

### Added

- `BaseFitter.fit()` gained a `frozen: List[bool]` parameter to lock specific parameters near their initial guess during fitting, via a new `_fit_preprocessing()` helper.
- Added a `LineFitter` class (`fitters/others.py`) for fitting straight-line models.
- Reworked `MixedDataFitter` to delegate to the existing per-distribution fitter classes (`ChiSquareFitter`, `ExponentialFitter`, `FoldedNormalFitter`, `GammaFitterSR/SS`, `HalfNormalFitter`, `LineFitter`, etc.) via a `fitter_dict`, and added a `fitter_dictionary` constructor param for supplying custom fitters — substantially widens which distributions can be mixed-fit.
- Extended `generators/generators.py` to generate synthetic data for many more distributions (ArcSine, Beta, ChiSquare, Exponential, FoldedNormal, GammaSR, etc.), not just Gaussian/Laplace/LogNormal/SkewNormal/Line.

### Changed

- Moved polynomial helper functions (`line`, `linear`, `quadratic`, `cubic`, `nth_polynomial`) from `distributions/others.py` into `distributions/backend/polynomials.py`.
- `SkewNormalDistribution` no longer requires `shape > 0` (removed the `NegativeShapeError` check) — negative shape values are now valid.

### Breaking Changes

- `BaseFitter.get_parameters()` renamed to `get_model_parameters()`.

## [1.0.2] - 2025-01-09

**PRs:** [PR #79] · **Issues:** [issue #78]

### Fixed

- `BaseDistribution.mean`/`median`/`variance`/`stddev`/`mode` properties previously always returned `None`; now correctly delegate to each distribution's `stats()`.

### Changed

- Consolidated duplicated per-distribution `mean`/`median`/`variance`/`stddev` property implementations into single `stats()` methods across `beta_d.py`, `chiSquare_d.py`, `exponential_d.py`, `gamma_d.py`, `gaussian_d.py`, `laplace_d.py`, `logNormal_d.py`, `skewNormal_d.py`, `uniform_d.py`.

## [1.0.1] - 2025-01-07

**PRs:** [PR #77]

### Fixed

- Type-hint compatibility fix in `ChiSquareDistribution` (`int | float` → `Union[int, float]`, PEP 604 syntax incompatible with then-supported Python versions).
- Doc build / Read the Docs configuration fix.

## [1.0.0] - 2025-01-07

Major stabilization release: full test suite, Sphinx documentation site, benchmarks, and an API cleanup/rename pass.

**PRs:** [PR #45], [PR #46], [PR #49], [PR #51], [PR #52], [PR #53], [PR #54], [PR #60], [PR #65], [PR #72], [PR #74], [PR #76] · **Issues:** [issue #7], [issue #35], [issue #38], [issue #39], [issue #42], [issue #44], [issue #48], [issue #50], [issue #55], [issue #56], [issue #57], [issue #58], [issue #59], [issue #61], [issue #62], [issue #63], [issue #64], [issue #68], [issue #69], [issue #70], [issue #71], [issue #73], [issue #75]

### Added

- Added `ArcSineDistribution` and `UniformDistribution`.
- Added `GammaDistributionSR` / `GammaDistributionSS` and matching `GammaFitterSR` / `GammaFitterSS` (shape-rate/shape-scale gamma parameterizations).
- Added a `scipy_like()` classmethod on distributions for scipy-compatible construction.
- Separated, correctness-focused PDF/CDF generation logic.
- Added parameter constraint validation on distributions.
- Added `errorHandling.py` with dedicated exception classes.
- Added a full pytest suite under `src/tests/test_distributions/`.
- Added a `benchmarks/` module and accuracy/speed benchmark docs.
- Added a full Sphinx documentation site — installation, tutorials, per-distribution/fitter API pages.
- Added an `examples/basic/*.py` example script for every distribution.

### Changed

- Standardized constructor/method signatures across distributions.
- Reworked `fitters/backend/baseFitter.py` and `generators/generators.py` internals.
- Bumped `mpyez` dependency 0.0.9a3 → 0.1.0.

### Breaking Changes

- Renamed modules/classes: `logNorm_d`→`logNormal_d`, `skewNorm_d`→`skewNormal_d`, `foldedHalfNormal_d`→`foldedNormal_d` (`FoldedHalfNormalDistribution`→`FoldedNormalDistribution`), with matching fitter renames (`logNorm_f`→`logNormal_f`, `skewNorm_f`→`skewNormal_f`, `foldedHalfNormal_f`→`foldedNormal_f`).
- `GammaDistribution`/`GammaFitter` split into `GammaDistributionSR`/`GammaDistributionSS` and `GammaFitterSR`/`GammaFitterSS` — old single-class API removed.
- Removed `NorrisDistribution` and `PowerLawDistribution` (and their fitters) from the public API.
- Relocated internal utility modules: `distributions/utilities.py`→`utilities_d.py`, `fitters/utilities.py`→`utilities_f.py`.

## [0.2.1] - 2024-12-05

**PRs:** [PR #37], [PR #41] · **Issues:** [issue #34], [issue #36]

### Added

- Added `ChiSquareDistribution` and `ChiSquareFitter`.
- Added `FoldedHalfNormalDistribution` and `FoldedHalfNormalFitter`.
- Added `HalfNormalDistribution` and `HalfNormalFitter`.
- Added `generate_multi_chi_squared_data`, `generate_multi_fhnd_data`, `generate_multi_hnd_data` generator functions.

### Changed

- Consolidated per-distribution utility/PDF helper functions into a new central `distributions/utilities.py` (replacing the old `distributions/backend/utilities.py`).
- Reworked internals of `exponential_d.py`, `gamma_d.py`, `gaussian_d.py`, `laplace_d.py`, `logNorm_d.py`, `beta_d.py`, `powerLaw_d.py`, `norris_d.py`.
- Moved `fitters/backend/utilities.py` → `fitters/utilities.py`.

## [0.2.0] - 2024-12-03

**PRs:** [PR #32], [PR #33] · **Issues:** [issue #22], [issue #31]

### Added

- Added `ExponentialDistribution` class (+ `exponential_()` function), `ExponentialFitter`, and `generate_multi_exponential_data`.

### Breaking Changes

- Unified distribution constructors (`GaussianDistribution`, `BetaDistribution`, `LaplaceDistribution`, `LogNormalDistribution`, `ArcSineDistribution`, etc.): removed the separate `with_amplitude()` classmethods and merged into each class's `__init__`, which now takes `amplitude` and `normalize` directly.
- Flipped the default normalization behavior: PDFs are now amplitude-scaled by default (`normalize=False`) instead of normalized-by-default; pass `normalize=True` explicitly to integrate to 1.

## [0.1.5a0] - 2024-11-30

**PRs:** [PR #26], [PR #28] · **Issues:** [issue #27]

### Added

- Added `Norris2005Distribution`/`Norris2011Distribution` (+ `norris2005()`/`norris2011()` functions) and `Norris2005Fitter`/`Norris2011Fitter`.
- Added `generate_multi_norris2005_data` and `generate_multi_norris2011_data` generator functions.

### Changed

- Reimplemented `gaussian_()`'s PDF in pure NumPy, dropping the compiled `sharedLib.cppModels` C extension to remove the platform-specific binary dependency.

### Breaking Changes

- Renamed the internal `_backend` package to `backend` under both `distributions` and `fitters` (import path change).
- `PowerLawDistribution`'s constructor changed from `PowerLawDistribution(alpha)` + separate `with_amplitude(amplitude, alpha)` classmethod to a single `PowerLawDistribution(amplitude=1.0, alpha=-1)`; `with_amplitude`/`powerLawWA` removed.

## [0.1.4] - 2024-11-24

**PRs:** [PR #15], [PR #25] · **Issues:** [issue #11], [issue #14], [issue #16], [issue #18], [issue #19], [issue #20], [issue #21], [issue #23], [issue #24]

### Added

- Added `BaseFitter.get_parameters()` for extracting parameter values/errors for selected sub-models by index.

### Changed

- Adopted `mpyez` for fitter plotting; consolidated `_plot_individual_fitter`/`format_param`, previously duplicated across `GaussianFitter`, `LaplaceFitter`, `LogNormalFitter`, `PowerLawFitter`, `SkewedNormalFitter`, into `BaseFitter`.
- Routed `MixedDataFitter`'s per-model dispatch through a shared `model_dict` lookup instead of a per-model if/elif chain.
- Deprecated `GaussianFitter.parameter_extractor()` in favor of `get_parameters()`.

### Breaking Changes

- `BaseFitter.plot_fit()` signature changed: removed `auto_label`, `fig_size`, `ax` params in favor of explicit `x_label`, `y_label`, `title`, `data_label`, `axis`.
- `MixedDataFitter.__init__()` renamed the `x_data`/`y_data` params to `x_values`/`y_values`.

## [0.1.4a1] - 2024-11-10

### Added

- Added `PowerLawDistribution` class and `PowerLawFitter`.
- Added a `generate_multi_powerlaw_data` generator function.

## [0.1.4a0] - 2024-11-02

### Added

- Added a compiled `sharedLib.cppModels` C++ backend; `GaussianDistribution`'s PDF computation now routes through it.
- Added a `version.py` module (`__version__`, `__author__`, `__email__`, `__license__`, `__url__`, `__description__`) and exposed these from the package `__init__.py`.
- Added `GaussianFitter.get_parameters()` as the successor to `parameter_extractor()`.

### Changed

- Renamed `fitters/_backend/multiFitter.py` to `fitters/_backend/baseFitter.py`.
- Deprecated `GaussianFitter.parameter_extractor()` in favor of `get_parameters()`.

## [0.1.3] - 2024-09-20

**PRs:** [PR #12] · **Issues:** [issue #10], [issue #13]

### Added

- Added module-level string constants (`GAUSSIAN`, `LAPLACE`, `LOG_NORMAL`, `SKEW_NORMAL`, `GAMMA`, `BETA`, `ARCSINE`, `LINE`, `QUADRATIC`, `CUBIC`, etc.) to `pymultifit/__init__.py`.
- Added Laplace model support to `MixedDataFitter`.
- Added input validation (`sanity_check`) to `MixedDataFitter`.

### Fixed

- Fixed `MixedDataFitter` not accounting for `skew_normal` needing 4 parameters in `_expected_param_count()`/`_get_bounds()`, which caused a parameter-count mismatch.
- Fixed `MixedDataFitter.fit()` not flattening nested `p0` before passing to `curve_fit`.

### Changed

- Moved the `others.py` helper module into the `distributions` subpackage.
- Renamed private distribution PDF functions to public (`_gaussian`→`gaussian_`, `_gamma`→`gamma_`, `_laplace`→`laplace_`, `_log_normal`→`log_normal_`).
- Replaced hardcoded model-name string literals with the new module-level constants throughout `MixedDataFitter`.

## [0.1.2] - 2024-08-19

**PRs:** [PR #5] · **Issues:** [issue #2], [issue #6], [issue #8], [issue #9]

### Added

- Added a `distributions` subpackage: `GaussianDistribution`, `LaplaceDistribution`, `LogNormalDistribution`, `SkewedNormalDistribution`, `ArcSineDistribution`, `BetaDistribution`, `GammaDistribution`.
- Added a `generators` subpackage for synthetic multi-modal data generation.
- Added `MixedDataFitter` for fitting a mixture of different model types (Gaussian, LogNormal, SkewedNormal, line) to a single dataset.
- Added an `others.py` module with `line`, `linear`, `quadratic`, `cubic`, `nth_polynomial` helper functions.

### Changed

- Moved fitters into a `fitters` subpackage with a shared `_backend` module.

### Breaking Changes

- Renamed fitter classes: `Gaussian`→`GaussianFitter`, `Laplace`→`LaplaceFitter`, `LogNormal`→`LogNormalFitter`, `SkewedNormal`→`SkewedNormalFitter`.
- Removed top-level re-exports from `pymultifit/__init__.py` — fitters and `BaseFitter` now live under `pymultifit.fitters`/`pymultifit.distributions`, no longer importable directly from `pymultifit`.
- Removed the `pymultifit.backend` module, superseded by `pymultifit.fitters._backend`.

## [0.1.1] - 2024-08-03

**PRs:** [PR #4] · **Issues:** [issue #3]

### Added

- Added a `Laplace` fitter to the top-level `pymultifit` package exports.
- Added `BaseFitter.parameter_extractor()` for extracting amplitude/mu/sigma from fit results (implemented for `Gaussian`).

### Fixed

- Fixed `BaseFitter.get_fit_values()` calling the single-component `_fitter` instead of the multi-component `_n_fitter`, producing wrong overall fit output.

### Changed

- Reordered `BaseFitter.plot_fit()` keyword arguments (`auto_label` now precedes `fig_size`).

### Breaking Changes

- Renamed the `BaseFitter.n_parameters` attribute to `n_par`.

## [0.1.0] - 2024-07-22

Initial public release.

**PRs:** [PR #1]

### Added

- Added the `MultiFitter` base class (`backend/multiFitter.py`) and Gaussian, Laplace, LogNormal, and Skewed-Normal multi-model fitters (`gaussian_f.py`, `laplace_f.py`, `logNorm_f.py`, `skewNorm_f.py`).

[PR #1]: https://github.com/syedalimohsinbukhari/pyMultiFit/pull/1
[PR #4]: https://github.com/syedalimohsinbukhari/pyMultiFit/pull/4
[PR #5]: https://github.com/syedalimohsinbukhari/pyMultiFit/pull/5
[PR #12]: https://github.com/syedalimohsinbukhari/pyMultiFit/pull/12
[PR #15]: https://github.com/syedalimohsinbukhari/pyMultiFit/pull/15
[PR #25]: https://github.com/syedalimohsinbukhari/pyMultiFit/pull/25
[PR #26]: https://github.com/syedalimohsinbukhari/pyMultiFit/pull/26
[PR #28]: https://github.com/syedalimohsinbukhari/pyMultiFit/pull/28
[PR #32]: https://github.com/syedalimohsinbukhari/pyMultiFit/pull/32
[PR #33]: https://github.com/syedalimohsinbukhari/pyMultiFit/pull/33
[PR #37]: https://github.com/syedalimohsinbukhari/pyMultiFit/pull/37
[PR #41]: https://github.com/syedalimohsinbukhari/pyMultiFit/pull/41
[PR #45]: https://github.com/syedalimohsinbukhari/pyMultiFit/pull/45
[PR #46]: https://github.com/syedalimohsinbukhari/pyMultiFit/pull/46
[PR #49]: https://github.com/syedalimohsinbukhari/pyMultiFit/pull/49
[PR #51]: https://github.com/syedalimohsinbukhari/pyMultiFit/pull/51
[PR #52]: https://github.com/syedalimohsinbukhari/pyMultiFit/pull/52
[PR #53]: https://github.com/syedalimohsinbukhari/pyMultiFit/pull/53
[PR #54]: https://github.com/syedalimohsinbukhari/pyMultiFit/pull/54
[PR #60]: https://github.com/syedalimohsinbukhari/pyMultiFit/pull/60
[PR #65]: https://github.com/syedalimohsinbukhari/pyMultiFit/pull/65
[PR #72]: https://github.com/syedalimohsinbukhari/pyMultiFit/pull/72
[PR #74]: https://github.com/syedalimohsinbukhari/pyMultiFit/pull/74
[PR #76]: https://github.com/syedalimohsinbukhari/pyMultiFit/pull/76
[PR #77]: https://github.com/syedalimohsinbukhari/pyMultiFit/pull/77
[PR #79]: https://github.com/syedalimohsinbukhari/pyMultiFit/pull/79
[PR #80]: https://github.com/syedalimohsinbukhari/pyMultiFit/pull/80
[PR #81]: https://github.com/syedalimohsinbukhari/pyMultiFit/pull/81
[PR #82]: https://github.com/syedalimohsinbukhari/pyMultiFit/pull/82
[PR #84]: https://github.com/syedalimohsinbukhari/pyMultiFit/pull/84
[PR #86]: https://github.com/syedalimohsinbukhari/pyMultiFit/pull/86
[PR #92]: https://github.com/syedalimohsinbukhari/pyMultiFit/pull/92
[PR #104]: https://github.com/syedalimohsinbukhari/pyMultiFit/pull/104
[PR #105]: https://github.com/syedalimohsinbukhari/pyMultiFit/pull/105
[PR #106]: https://github.com/syedalimohsinbukhari/pyMultiFit/pull/106
[PR #107]: https://github.com/syedalimohsinbukhari/pyMultiFit/pull/107
[PR #111]: https://github.com/syedalimohsinbukhari/pyMultiFit/pull/111
[PR #112]: https://github.com/syedalimohsinbukhari/pyMultiFit/pull/112
[PR #114]: https://github.com/syedalimohsinbukhari/pyMultiFit/pull/114
[PR #116]: https://github.com/syedalimohsinbukhari/pyMultiFit/pull/116
[PR #120]: https://github.com/syedalimohsinbukhari/pyMultiFit/pull/120
[PR #123]: https://github.com/syedalimohsinbukhari/pyMultiFit/pull/123
[PR #124]: https://github.com/syedalimohsinbukhari/pyMultiFit/pull/124
[PR #125]: https://github.com/syedalimohsinbukhari/pyMultiFit/pull/125
[PR #126]: https://github.com/syedalimohsinbukhari/pyMultiFit/pull/126
[PR #128]: https://github.com/syedalimohsinbukhari/pyMultiFit/pull/128
[PR #140]: https://github.com/syedalimohsinbukhari/pyMultiFit/pull/140
[PR #141]: https://github.com/syedalimohsinbukhari/pyMultiFit/pull/141
[PR #152]: https://github.com/syedalimohsinbukhari/pyMultiFit/pull/152
[PR #164]: https://github.com/syedalimohsinbukhari/pyMultiFit/pull/164
[issue #2]: https://github.com/syedalimohsinbukhari/pyMultiFit/issues/2
[issue #3]: https://github.com/syedalimohsinbukhari/pyMultiFit/issues/3
[issue #6]: https://github.com/syedalimohsinbukhari/pyMultiFit/issues/6
[issue #7]: https://github.com/syedalimohsinbukhari/pyMultiFit/issues/7
[issue #8]: https://github.com/syedalimohsinbukhari/pyMultiFit/issues/8
[issue #9]: https://github.com/syedalimohsinbukhari/pyMultiFit/issues/9
[issue #10]: https://github.com/syedalimohsinbukhari/pyMultiFit/issues/10
[issue #11]: https://github.com/syedalimohsinbukhari/pyMultiFit/issues/11
[issue #13]: https://github.com/syedalimohsinbukhari/pyMultiFit/issues/13
[issue #14]: https://github.com/syedalimohsinbukhari/pyMultiFit/issues/14
[issue #16]: https://github.com/syedalimohsinbukhari/pyMultiFit/issues/16
[issue #18]: https://github.com/syedalimohsinbukhari/pyMultiFit/issues/18
[issue #19]: https://github.com/syedalimohsinbukhari/pyMultiFit/issues/19
[issue #20]: https://github.com/syedalimohsinbukhari/pyMultiFit/issues/20
[issue #21]: https://github.com/syedalimohsinbukhari/pyMultiFit/issues/21
[issue #22]: https://github.com/syedalimohsinbukhari/pyMultiFit/issues/22
[issue #23]: https://github.com/syedalimohsinbukhari/pyMultiFit/issues/23
[issue #24]: https://github.com/syedalimohsinbukhari/pyMultiFit/issues/24
[issue #27]: https://github.com/syedalimohsinbukhari/pyMultiFit/issues/27
[issue #31]: https://github.com/syedalimohsinbukhari/pyMultiFit/issues/31
[issue #34]: https://github.com/syedalimohsinbukhari/pyMultiFit/issues/34
[issue #35]: https://github.com/syedalimohsinbukhari/pyMultiFit/issues/35
[issue #36]: https://github.com/syedalimohsinbukhari/pyMultiFit/issues/36
[issue #38]: https://github.com/syedalimohsinbukhari/pyMultiFit/issues/38
[issue #39]: https://github.com/syedalimohsinbukhari/pyMultiFit/issues/39
[issue #42]: https://github.com/syedalimohsinbukhari/pyMultiFit/issues/42
[issue #44]: https://github.com/syedalimohsinbukhari/pyMultiFit/issues/44
[issue #48]: https://github.com/syedalimohsinbukhari/pyMultiFit/issues/48
[issue #50]: https://github.com/syedalimohsinbukhari/pyMultiFit/issues/50
[issue #55]: https://github.com/syedalimohsinbukhari/pyMultiFit/issues/55
[issue #56]: https://github.com/syedalimohsinbukhari/pyMultiFit/issues/56
[issue #57]: https://github.com/syedalimohsinbukhari/pyMultiFit/issues/57
[issue #58]: https://github.com/syedalimohsinbukhari/pyMultiFit/issues/58
[issue #59]: https://github.com/syedalimohsinbukhari/pyMultiFit/issues/59
[issue #61]: https://github.com/syedalimohsinbukhari/pyMultiFit/issues/61
[issue #62]: https://github.com/syedalimohsinbukhari/pyMultiFit/issues/62
[issue #63]: https://github.com/syedalimohsinbukhari/pyMultiFit/issues/63
[issue #64]: https://github.com/syedalimohsinbukhari/pyMultiFit/issues/64
[issue #66]: https://github.com/syedalimohsinbukhari/pyMultiFit/issues/66
[issue #67]: https://github.com/syedalimohsinbukhari/pyMultiFit/issues/67
[issue #68]: https://github.com/syedalimohsinbukhari/pyMultiFit/issues/68
[issue #69]: https://github.com/syedalimohsinbukhari/pyMultiFit/issues/69
[issue #70]: https://github.com/syedalimohsinbukhari/pyMultiFit/issues/70
[issue #71]: https://github.com/syedalimohsinbukhari/pyMultiFit/issues/71
[issue #73]: https://github.com/syedalimohsinbukhari/pyMultiFit/issues/73
[issue #75]: https://github.com/syedalimohsinbukhari/pyMultiFit/issues/75
[issue #78]: https://github.com/syedalimohsinbukhari/pyMultiFit/issues/78
[issue #83]: https://github.com/syedalimohsinbukhari/pyMultiFit/issues/83
[issue #87]: https://github.com/syedalimohsinbukhari/pyMultiFit/issues/87
[issue #88]: https://github.com/syedalimohsinbukhari/pyMultiFit/issues/88
[issue #89]: https://github.com/syedalimohsinbukhari/pyMultiFit/issues/89
[issue #90]: https://github.com/syedalimohsinbukhari/pyMultiFit/issues/90
[issue #91]: https://github.com/syedalimohsinbukhari/pyMultiFit/issues/91
[issue #94]: https://github.com/syedalimohsinbukhari/pyMultiFit/issues/94
[issue #95]: https://github.com/syedalimohsinbukhari/pyMultiFit/issues/95
[issue #97]: https://github.com/syedalimohsinbukhari/pyMultiFit/issues/97
[issue #99]: https://github.com/syedalimohsinbukhari/pyMultiFit/issues/99
[issue #100]: https://github.com/syedalimohsinbukhari/pyMultiFit/issues/100
[issue #101]: https://github.com/syedalimohsinbukhari/pyMultiFit/issues/101
[issue #102]: https://github.com/syedalimohsinbukhari/pyMultiFit/issues/102
[issue #109]: https://github.com/syedalimohsinbukhari/pyMultiFit/issues/109
[issue #110]: https://github.com/syedalimohsinbukhari/pyMultiFit/issues/110
[issue #115]: https://github.com/syedalimohsinbukhari/pyMultiFit/issues/115
[issue #117]: https://github.com/syedalimohsinbukhari/pyMultiFit/issues/117
[issue #118]: https://github.com/syedalimohsinbukhari/pyMultiFit/issues/118
[issue #119]: https://github.com/syedalimohsinbukhari/pyMultiFit/issues/119
[issue #121]: https://github.com/syedalimohsinbukhari/pyMultiFit/issues/121
[issue #127]: https://github.com/syedalimohsinbukhari/pyMultiFit/issues/127

[2.0.1]: https://github.com/syedalimohsinbukhari/pyMultiFit/compare/v2.0.0...v2.0.1
[2.0.0]: https://github.com/syedalimohsinbukhari/pyMultiFit/compare/v1.0.9...v2.0.0
[1.0.9]: https://github.com/syedalimohsinbukhari/pyMultiFit/compare/v1.0.8...v1.0.9
[1.0.8]: https://github.com/syedalimohsinbukhari/pyMultiFit/compare/v1.0.7...v1.0.8
[1.0.7]: https://github.com/syedalimohsinbukhari/pyMultiFit/compare/v1.0.6...v1.0.7
[1.0.6]: https://github.com/syedalimohsinbukhari/pyMultiFit/compare/v1.0.5-experimental...v1.0.6
[1.0.5-experimental]: https://github.com/syedalimohsinbukhari/pyMultiFit/compare/v1.0.4-experimental...v1.0.5-experimental
[1.0.4-experimental]: https://github.com/syedalimohsinbukhari/pyMultiFit/compare/v1.0.3...v1.0.4-experimental
[1.0.3]: https://github.com/syedalimohsinbukhari/pyMultiFit/compare/v1.0.2...v1.0.3
[1.0.2]: https://github.com/syedalimohsinbukhari/pyMultiFit/compare/v1.0.1...v1.0.2
[1.0.1]: https://github.com/syedalimohsinbukhari/pyMultiFit/compare/v1.0.0...v1.0.1
[1.0.0]: https://github.com/syedalimohsinbukhari/pyMultiFit/compare/v0.2.1...v1.0.0
[0.2.1]: https://github.com/syedalimohsinbukhari/pyMultiFit/compare/v0.2.0...v0.2.1
[0.2.0]: https://github.com/syedalimohsinbukhari/pyMultiFit/compare/v0.1.5a0...v0.2.0
[0.1.5a0]: https://github.com/syedalimohsinbukhari/pyMultiFit/compare/v0.1.4...v0.1.5a0
[0.1.4]: https://github.com/syedalimohsinbukhari/pyMultiFit/compare/v0.1.4a1...v0.1.4
[0.1.4a1]: https://github.com/syedalimohsinbukhari/pyMultiFit/compare/v0.1.4a0...v0.1.4a1
[0.1.4a0]: https://github.com/syedalimohsinbukhari/pyMultiFit/compare/v0.1.3...v0.1.4a0
[0.1.3]: https://github.com/syedalimohsinbukhari/pyMultiFit/compare/v0.1.2...v0.1.3
[0.1.2]: https://github.com/syedalimohsinbukhari/pyMultiFit/compare/v0.1.1...v0.1.2
[0.1.1]: https://github.com/syedalimohsinbukhari/pyMultiFit/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/syedalimohsinbukhari/pyMultiFit/releases/tag/v0.1.0
