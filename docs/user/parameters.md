# Parameters

Every physical coefficient and every default setting of a solver is in a TOML file under `src/skymamba/defaults/`, with its unit, its status
and its source. Constants such as the speed of light are not: they are CODATA values from scipy.

## Look one up

```python
from skymamba.parameters import default_parameters

step = default_parameters().param("ray3d.max_step_km")
print(step.value, step.unit, step.status)
print(step.source)
```

```text
5.0 km assumed
300 rays: 10 km changes no landing point by more than 1 m; 5 km samples structures of about 10 km along a level ray
```

| Status | Meaning |
|---|---|
| `sourced` | read in the document that the source names |
| `assumed` | a choice; the source says why |
| `unknown` | not established: using it raises an error |
| `override` | changed by you |

`default_parameters().table_md()` gives all of them as a table.

## Change some

Write only what you change. A bare value is enough. You can add a source, and should:

```toml
# my_run.toml
[ray3d]
max_step_km = { value = 2.0, source = "convergence test for my bubble" }

[collision]
nu_en_n2_a = 2.5e-17
```

```python
from skymamba.parameters import load_parameters

params = load_parameters("my_run.toml", overrides={"homing.tol_km": 0.1})
print([p.key for p in params.params() if p.status == "override"])
```

```text
['collision.nu_en_n2_a', 'ray3d.max_step_km', 'homing.tol_km']
```

A name that does not exist is an error, because it is nearly always a typing mistake. The sections have the names of the solvers, not of
the modules: `ray2d`, `ray3d`, `homing`, `vertical`, `collision`, `layers1d` and so on.

## Use them

Functions take `params`. `None` means the shipped values. An argument of the function wins over `params`:

```python
from skymamba.ionosphere.analytic import ChapmanLayer
from skymamba.raytrace.ray3d import trace

layer = ChapmanLayer(peak_ne_m3=1e12, peak_km=300.0, scale_km=50.0)
rays = trace(layer, 10e6, 20.0, 45.0, tx_lat_deg=40.0, tx_lon_deg=-80.0, params=params)
finer = trace(layer, 10e6, 20.0, 45.0, tx_lat_deg=40.0, tx_lon_deg=-80.0, params=params, step_km=1.0)
```

Structures take them through a method of their own:

```python
from skymamba.ionosphere.structures.bubble import PlasmaBubble

wide = load_parameters(overrides={"bubble.width_km": 200.0})
bubble = PlasmaBubble.from_parameters(wide, lon_deg=-60.0)
print(bubble.width_km, bubble.wall_km)
```

```text
200.0 20.0
```

## Keep a record

`params.fingerprint()` is a short hash of all values. Store it, or better the TOML file, with your results. Two runs with the same version of
skymamba and the same fingerprint used the same numbers.
