# geophysix

> Physical constants, Earth geometry and atmospheric state, on any array library.

geophysix is the GeoStack's library of closed-form physical facts about the Earth, its air and its sea water: constants, the ellipsoid and the sphere, rotation, thermodynamics, the wind, the sea-water equation of state and column units. It is GeoNumerics tier 0 and imports nothing from the rest of the stack but the array backend of pipekit-array.

The formulas are written in the [Python array API standard](https://data-apis.org/array-api/latest/): NumPy in gives NumPy out, and JAX, torch, CuPy or dask arrays give the same back, on the same device. An xarray DataArray gives a DataArray back, aligned by dimension name. JAX is never imported at module level, so the same functions run under `jit`, `vmap` and `grad` when you pass JAX arrays and need nothing else installed when you do not.

## Installation

::::{tab-set}
:::{tab-item} uv

```bash
uv add geophysix
```
:::
:::{tab-item} pip

```bash
pip install geophysix
```
:::
:::{tab-item} From source

```bash
git clone https://github.com/jejjohnson/geophysix.git
cd geophysix
uv run poe install
```
:::
::::

## Status

The public modules `constants`, `earth`, `rotation`, `thermo`, `wind`, `seawater` and `columns` are available; the [API reference](xref:api#geophysix) lists every function. Tides, sunlight, the surface layer and a nonlinear equation of state for sea water are planned in the [issues](https://github.com/jejjohnson/geophysix/issues).

## Tutorials

[A planet on an envelope](tutorials.md) is the contents of our tutorial series: 28 notebooks on the Earth in formulas you can work by hand, from the weight of the air to a weather balloon and another planet. None of them is written yet, and the page says what each one will teach.

## Design rules

1. **A closed-form fact at a point.** Anything on a grid or a field belongs above, in gridax or diagnostix.
2. **SI units everywhere.** Degrees versus radians is an explicit argument.
3. **Constants enter in the input's dtype**, so float32 stays float32.
4. **Fail with a typed exception.** Everything raised derives from [`GeophysixError`](xref:api#geophysix.GeophysixError), which is a `ValueError`.
