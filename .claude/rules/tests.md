---
paths:
  - "tests/**"
---

# Tests

## What enforces them

Most rules here are tests, so CI tells you when one breaks. Read a test's docstring before changing what it checks.

| Test | Enforces |
|---|---|
| `tests/test_public_api.py` | `__all__` sorted, unique and importable; `SUBMODULES` is exactly the set of modules; every submodule declares a sorted `__all__`; the `py.typed` marker ships; `__version__` is dotted |
| `tests/test_capabilities.py` | `docs/api/capabilities.md` is current; no name is bound to two different objects |
| `tests/test_array_kinds.py` | Every public function that takes arrays has a `Call` in `tests/_calls.py`; NumPy, `array_api_strict` on two devices, JAX (eager and `jit`), dask, torch and xarray each give their own kind, dtype and device back and agree with NumPy; torch gradients equal JAX's |
| CI job "geophysix without JAX and xarray" | The install with no extras passes the tests |
| CI job "geophysix on torch" | The same on CPU torch 2.10, which the other jobs do not install |
| `--doctest-modules` on `src/geophysix` (`addopts`) | Every docstring `Examples:` block runs and prints what it says |
| `tests/test_exceptions.py` | The hierarchy: every error is a `GeophysixError`, which is a `ValueError`; `BackendError` is pipekit's |
| `tests/test_build_docs.py` | The two-tool docs pipeline: inventory parsing, anchor repair, link checking, the inventory port and the absolute nav URL in `docs/myst.yml`, the files copied to the site root (`ROOT_FILES`) |
| `tests/conftest.py` | `jax_enable_x64` is on whenever JAX is importable |
| `[tool.coverage.report] fail_under = 90` | Coverage of `src/geophysix` in the unit tier on CI and in `uv run poe test-cov` |
| `strict_markers = true` | Only the registered tier markers (`docs`, `slow`, `integration`, `validation`) exist |
| ruff (`select = E, F, I, UP, B, SIM, RUF`), ty | Lint (the whole repo), format, types on `src/geophysix` and `scripts` |

Each physical function adds its own tests as `add-physical-function` lays out: an oracle test, a property test, a `jit` / `vmap` / `grad` smoke test that skips without JAX, and a `Call` in `tests/_calls.py`, which runs the function on every array kind.

### Test tiers

The markers are registered in `pyproject.toml` (`strict_markers = true`):

- **Unmarked (unit):** offline, deterministic, at most 5 s. The job summary lists every test over that, and CI fails one that takes over 10 s in a file the pull request changes. The margin is for slow runners and for compilation, which the first test to need a function pays for.
- **`@pytest.mark.docs`:** reads a README, a docs page, a notebook or a skill card. A docs-only pull request runs only these, so CI fails an unmarked test that opens such a file.
- **`@pytest.mark.slow`:** correct but over 5 s (a large sweep, a long fit). Make it smaller first. For a parametrised test, mark only the expensive cases (`pytest.param(..., marks=pytest.mark.slow)`).
- **`@pytest.mark.integration`:** an end-to-end workflow, an optional dependency or an external tool, or several stack libraries together.
- **`@pytest.mark.validation`:** compares with a reference outside the repository: published numbers, data, another implementation.

| Event | Tiers |
|---|---|
| Pull request | unit and docs, by what changed |
| Pull request with the `ci:full` label | slow and integration too |
| Push to main, or `gh workflow run ci.yml --ref <branch>` | unit, docs, slow, integration |
| Weekly (`full-tests.yml`) | all, on the lowest and the newest Python |

Coverage of the unit tier is gated by `fail_under` in `pyproject.toml`. A failure on main files an issue labelled `ci-failure`, and the next run that passes the same tests closes it. `uv run --script .github/scripts/ci.py plan origin/main` shows what a branch would run. What differs from other repositories goes in `[tool.geostack.ci]` in `pyproject.toml`; `ci.yml` and the `ci*.py` scripts are synced from pypackage_template and are never edited here. The "Environments" workflow (`environments.yml`) runs the unit tests again without JAX and xarray, and on torch.

### Tests that assert on random draws

geophysix draws no random numbers. Its property tests use `hypothesis`; a failing example is pinned with an explicit `@example` so it keeps being run.

- **Incidental randomness** (any draw would do): seed it (`random.Random(0)`, `numpy.random.default_rng(0)`, a fixed key) so a failure reproduces.
- **Sampling behaviour under test** (a Monte Carlo estimate, a statistical property): bound the statistic by its own sampling distribution (a number of standard errors, a test's p-value floor), not by a tolerance tuned on one draw, and say in a comment where the bound comes from.
