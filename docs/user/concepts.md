# One medium for every solver

skymamba is built on one idea. **A solver knows nothing about where the ionosphere comes from. It asks a `Medium` for its state at the
points it needs.** A formula, a table, IRI, a GITM file and your own class are all the same to a ray tracer, an absorption integral or a
figure.

```none
formula, IRI, model file, your class     structures: sporadic E, wave, bubble
                       \                     /
                        +----- Medium -----+
                                 |
      +------------+-------------+-------------+--------------+
    rays      absorption   scintillation   level layers   figures
```

A medium has one method that matters:

```python
from skymamba.ionosphere.analytic import ChapmanLayer

medium = ChapmanLayer(peak_ne_m3=1e12, peak_km=300.0, scale_km=50.0, nu_hz=1e4, b_enu_t=(0.0, 2e-5, -4e-5))
state = medium.state(lat_deg=40.0, lon_deg=-80.0, alt_km=[250.0, 300.0], time_s=0.0)
print(state.ne_m3.shape, state.grad_ne_m3_km.shape, state.nu_hz.shape, state.b_t.shape)
```

```text
(2,) (2, 3) (2,) (2, 3)
```

| Field of the state | What | Unit |
|---|---|---|
| `ne_m3` | electron density | m⁻³ |
| `grad_ne_m3_km` | its gradient: east, north, up | m⁻³ per km |
| `dne_dt_m3_s` | its rate of change, for Doppler shifts | m⁻³ per s |
| `nu_hz` | electron collision frequency for momentum transfer, or `None` | s⁻¹ |
| `b_t` | magnetic field: east, north, up, or `None` | T |

Below its lowest level a medium is free space. Outside its other limits, which are its top, its sides and its times, the density is NaN at every height, and a ray ends there.

The solver for level layers takes arrays of heights and densities. Sample a medium to get them; the
[sporadic-E example](../examples/sporadic_e.md) does. Scintillation has `VerticalPlane.sample`.

## Structures

A `Structure` multiplies the density by a factor and adds a density. `PerturbedMedium` applies structures to a medium in the order given and
returns a medium:

```python
from skymamba.ionosphere.analytic import PerturbedMedium
from skymamba.ionosphere.structures.sporadic_e import SporadicELayer
from skymamba.ionosphere.structures.wave import TravellingWave

wave = TravellingWave(amplitude=0.1, wavelength_km=300.0, period_s=1800.0, lat_deg=40.0, lon_deg=-80.0, azimuth_deg=150.0)
layer = SporadicELayer(lat_deg=40.0, lon_deg=-80.0, foEs_hz=5e6)
disturbed = PerturbedMedium(medium, [wave, layer])
```

The order matters. The wave above comes first and does not change the sporadic-E layer. The other way round it does.

| Structure | What it does |
|---|---|
| `structures.wave.TravellingWave`, `ConcentricWave` | travelling disturbance with straight or circular fronts |
| `structures.sporadic_e.SporadicELayer` | thin layer with patches, tilt, billows and clouds |
| `structures.bubble.PlasmaBubble`, `bubble_train` | depletion along the field lines of a dipole |
| `structures.irregularity.IrregularityField` | random power-law structure along the field lines |

They are shapes, not solutions of the equations of the plasma. Nothing links, for example, the period of a wave to its wavelength.

## Units

Every name carries its unit: `freq_hz`, `alt_km`, `ne_m3`, `b_t`. All units are SI, except that distances and heights are in km. The full-wave
solvers work on small windows and take metres: there the names end in `_m`. `skymamba.units` converts densities and plasma
frequencies.

## Conventions

- **Azimuth** is in degrees clockwise from north. **Elevation** is above the horizon.
- **Vectors** are (east, north, up) at the point where they are.
- **The time dependence is exp(+iωt).** An absorbed wave then has a refractive index with a negative imaginary part. Books and codes that use
  exp(−iωt) have the opposite sign for every phase and every imaginary part.
- **The Earth is a sphere** of 6371 km. A geodetic latitude is used as if it were geocentric. An ellipsoid would change ranges by up to
  0.6 %, most on north-south paths near the equator.
- **Times** are UTC and always given. No function uses "now".
- **Collision frequency.** A medium holds the momentum-transfer frequency. The Sen-Wyller formula uses the mono-energetic one, which is 2/5
  of it in air. The absorption functions convert it. Never put the mono-energetic frequency into a medium: absorption would be 2.5 times
  too small.
- **O and X.** For X = (fp/f)² below 1, O is the wave that the magnetic field does not touch when it travels across the field.
  `skymamba.physics.appleton_hartree` defines the labels above X = 1.

## Results

Ray tracers return `RayPath`, absorption along a ray returns `AbsorptionResult`, and full-wave solvers can give a `WaveField`. A ray has three
lengths, and they differ inside the plasma:

| | |
|---|---|
| `group_path_km` | speed of light times the travel time of a pulse |
| `phase_path_km` | the phase, as a length in vacuum |
| `ray_length_km` | the length of the curve |

How a ray ended is in `ray.status`. Something that physics allows, such as a ray that escapes, is a status and not an error. If a result
is doubtful you get an `AccuracyWarning` or a `ValidityWarning`. Do not silence them.
