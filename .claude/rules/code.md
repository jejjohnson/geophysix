---
paths:
  - "src/**"
  - "scripts/**"
---

# Code

## What it is built on

Each foundation brings a rule. Breaking one runs fine on your machine and fails in someone else's pipeline or in CI.

| Foundation | The package uses it for | The rule it brings |
|---|---|---|
| **NumPy ≥ 2.0** | The default namespace; every function runs on it | NumPy in gives NumPy out; no function needs JAX or xarray installed. |
| **pipekit-array** (`pipekit_array.arrays`) | The namespace, the dtype and the device of a call, and DataArrays | A change to them is made there, so that radiomax and gridax get it too. Only functions of the array API standard are called on the namespace; `array_api_strict` in the tests refuses the rest. |
| **JAX** (optional extra `jax`) | The same functions under `jit`, `vmap` and `grad` | Never imported at module level; used only when the caller passes JAX arrays, or a record that holds one. |
| **xarray** (extra `xarray`) | A DataArray in, a DataArray out | Never imported; looked up in `sys.modules` once a DataArray can exist. |
| **`dataclasses`** | Records such as an ellipsoid | `frozen=True`, `slots=True`, floats only, passed as keyword arguments with defaults. |
| **pyproj, gsw, hypothesis, array-api-strict, dask** (the `test` group) | Reference results and property tests | Never a runtime import; an oracle test skips when its package is missing. |
| **pytest + `--doctest-modules`** | The suite and every docstring `Examples:` block | An example's expected output is what the code prints; a stale example is a failing test. |

## Reuse before you write

| You are about to write… | Use instead |
|---|---|
| A hand-written Earth radius, flattening or eccentricity | `geophysix.earth.WGS84`, `SPHERE` or `sphere(R)`, and the constants in `geophysix.constants.STANDARD` |
| A hand-written `g = 9.81` | `geophysix.constants.STANDARD.standard_gravity` |
| A haversine or great-circle distance | `geophysix.earth` (#19) |
| A Coriolis parameter, `2 Ω sin φ`, or an Earth rotation rate | `geophysix.rotation.coriolis`, `beta`, `beta_plane`; Ω is `earth.rotation_rate` |
| An ideal-gas law, a virtual or potential temperature (or T from θ), a hypsometric thickness, w from ω, a (saturation) vapour pressure, a relative humidity | `geophysix.thermo` |
| A wind speed, a meteorological wind direction, or u and v from them | `geophysix.wind` |
| A Monin–Obukhov stability function, a log-law friction velocity, an Obukhov length, a convective velocity, κ = 0.4 | `geophysix.surface_layer`, `STANDARD.von_karman` |
| A linear sea-water density, buoyancy or reduced gravity | `geophysix.seawater` |
| A column-unit conversion, `p / (k_B T)`, a dry-air column, a molecules-per-area to mixing-ratio conversion | `geophysix.columns.convert`, `geophysix.thermo.number_density`, `geophysix.columns.dry_air_column`, `mixing_ratio_from_column` |
| `xp = np if isinstance(x, np.ndarray) else jnp`, or `x.astype(float)` on an input | `namespace_of`, `floating_inputs` from `pipekit_array.arrays` |
| `isinstance(x, xr.DataArray)`, or a call to `xr.apply_ufunc` | `@elementwise` from `pipekit_array.kernels` and `is_dataarray` from `pipekit_array.arrays`; `geophysix._src.labelled.apply_along` for a function that changes the length of a named dimension |
| A constant as an array of the input's dtype, on its device | `pipekit_array.arrays.like` |
| A frozen record that must cross `jit` | `pipekit_array.arrays.register_record` (and `geophysix._src._records.is_concrete` for checks that skip tracers) |
| A new exception for a bad body, unit or latitude | `EarthError`, `UnitError`, `RangeError` |

## The contracts

Everything composes because it keeps these contracts; the tests in "What enforces them" check most of them.

### 1. Public functions

- **Arrays.** One implementation in functions of the Python array API standard. `xp, (x, y) = floating_inputs(x, y)` opens every function. The namespace comes from the inputs: NumPy in gives NumPy out, JAX in gives JAX out, and the same for every array-API library; Python numbers, sequences and NumPy arrays join the other library. An unknown array, or two other libraries in one call, raise `BackendError`. JAX is never imported at module level.
- **xarray.** A DataArray in gives a DataArray out, aligned by dimension name; `@elementwise` on the public function does it (`n_outputs=` above one). It takes every other carrier with a pipekit adapter too (`DimArray`, `GeoArray`). The result has the dimensions of all the inputs, their coordinates, no name and no attributes. An unlabelled array with dimensions next to a DataArray raises `ValueError`. The coordinates keep their attributes. `cell_area` (`dims=`) and `hypsometric_thickness` (`dim=`) change a dimension's length, so with DataArrays they need its name; they go through `apply_along`.
- **dtype and device.** float32 stays float32; integer arrays become the namespace's default float. A constant enters through `like`, in the input's dtype and on its device. An array of the call's library is cast with `astype(copy=False)` and never rebuilt with `asarray`, which detaches a torch tensor in torch 2.5 and 2.10.
- **SI units everywhere.** Metres, kilograms, seconds, kelvin, pascals. Angles are degrees or radians by an explicit argument, never by guessing from the magnitude.
- **Records.** Parameters that belong together (an ellipsoid, a gas) are frozen `dataclasses` of floats, passed as keyword arguments with a default (decided in #14).
- **Honest limits.** The poles, `e = 0` (the sphere) and other degenerate points return the correct limit, not `nan`; a gradient through a branch uses the double-`where` pattern so that it is finite.
- **Pure.** Return a new array and never mutate the input.
- **Documented.** Google-style docstring in the `python-style` layout: a one-line summary, the defining equation in Unicode (`eman-style-math`, no `$…$` in docstrings), `Args:` (meaning, symbol and unit, no type), `Returns:`, `Raises:` and an executable `Examples:` block.

### 2. Exceptions

- Every error derives from `GeophysixError`, which is a `ValueError`: `EarthError` (a bad body), `UnitError` (an unknown unit), `RangeError` (a latitude out of range). The one exception is the array backend, which is shared: pipekit's `BackendError` (a `TypeError` and a `ValueError`) for an array of an unknown library, or of several in one call, and a plain `ValueError` for an input that is not real or an unlabelled array next to a DataArray. A new error goes into `exceptions.py`, is exported, and joins the list in `tests/test_exceptions.py`.

### The public API

- Private code lives in `src/geophysix/_src/<module>/`; the public modules re-export it. Export a public name from its module's `__all__`; both stay in plain `sorted()` order, which `tests/test_public_api.py` checks (ruff's `RUF022` is off: its isort-style order differs). `src/geophysix/__init__.py` exports `__version__` and the exceptions only.
- A new module declares a sorted `__all__`, joins `SUBMODULES` in `tests/test_public_api.py`, and gets its own page in `docs/api/` (a `::: geophysix.<module>` block), a `nav` entry in `mkdocs.yml` and a row in `docs/api/index.md`; a name on an existing module's page is picked up by its `:::` block.
- Run `uv run poe capabilities` after any public API change.
- Link prose to the API by the public name (``[`earth.radius`](xref:api#geophysix.earth.radius)``), see "Documentation".

## House style: Python

`python-style` is the house style. Its general rules hold in every package built from this template:

- Python 3.12+, `from __future__ import annotations` in every module, type hints on every public function, `X | None` over `Optional`, specific exceptions with `raise … from …`, pure functions with side effects isolated and explicit.
- Every module opens with a docstring saying what it holds, in one or two sentences.
- Docstrings follow the layout in "The contracts" above; `Examples:` gives two or three cases (typical, edge, composition), each building its own small data, and `References:` names the paper when one defines the method.
- Comments go above the line, never beside it. A mathematical line has its Unicode equation above it (`# x̄ = (1/N) ∑ᵢ xᵢ`), a long function is split into stages with step headers (`# --- whiten ---`), and every other comment says why, not what.
- Names are descriptive (`posterior_precision`, not `Lam`); the symbol lives only in the equation comment.
- One operation per line, no nested calls that hide an intermediate result, 88 columns.
- One package base error; subclasses are named by what failed.
- Extract only real duplicates (code that must change together); code that merely looks alike stays separate.

Its JAX/Equinox rules apply when the package uses JAX: logic under `pkg/_src/` with public modules that only re-export, jaxtyping with the shared dim vocabulary, einx instead of `axis=` / `.T` / `reshape` / `[:, None]`, lineax for solves, arrays in `eqx.Module`s with `__check_init__` and `eqx.error_if`, `key` keyword-only and last, no silent dtype casts, `get_config()` / `from_config()`, and the four tests per public forward function (closed-form oracle, hypothesis properties, gradient check, transform invariance).

geophysix computes through plain functions and frozen `dataclasses` of floats where `python-style` uses `eqx.Module`, because NumPy in must give NumPy out and JAX stays optional; a record that must cross a `jit` boundary is registered as a pytree through the private `geophysix._src._records` helper. Errors derive from `GeophysixError`, which is itself a `ValueError`, so `except ValueError` keeps working. Doctests print exact floats only when the value is exactly representable; otherwise they round.

**CLIs and scripts** use `cyclopts` for arguments and `loguru` for output; never argparse, click, typer, progress `print`s or stdlib `logging`. For a repo script they are in the `dev` group already; geophysix has no CLI. `scripts/capabilities.py` still uses `argparse` and `print`; move it over when you next change it (`scripts/build_docs.py` shows the pattern: a `cyclopts.App` with `@app.default`, and `loguru` for every message).
